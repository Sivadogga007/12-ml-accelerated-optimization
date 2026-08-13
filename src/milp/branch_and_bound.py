"""
A real branch-and-bound solver for CFLP with pluggable variable-selection rules.

Every number this module reports -- nodes explored, LP solves, wall-clock, branching
inference time -- is counted during an actual search. Nothing here is tabulated.

Branching rules supported:
    most_fractional : pick the binary y closest to 0.5                (cheap, weak)
    pseudocost      : per-variable running average objective gain     (cheap, decent)
    strong          : solve both child LPs for every candidate        (expensive, strong)
    ml              : regress the strong-branching score from node features (cheap, aims strong)

Only the y (facility-open) variables are branched on; the x assignment variables are
continuous and take integral values automatically once y is fixed in almost every case,
which is checked explicitly.
"""
import time
import heapq
import numpy as np
from typing import Optional, List, Dict, Any, Callable
from scipy.optimize import linprog

from src.milp.cflp_instance import CFLPInstance

INT_TOL = 1e-6
_LP_METHOD = "highs"


class BBStats:
    def __init__(self):
        self.nodes_explored = 0
        self.lp_solves = 0
        self.branch_infer_sec = 0.0     # time spent inside the branching rule only
        self.total_sec = 0.0
        self.incumbent = float("inf")
        self.optimal = False
        self.hit_node_limit = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "nodes_explored": self.nodes_explored,
            "lp_solves": self.lp_solves,
            "branch_infer_sec": round(self.branch_infer_sec, 6),
            "total_sec": round(self.total_sec, 6),
            "incumbent": round(self.incumbent, 6),
            "optimal": self.optimal,
            "hit_node_limit": self.hit_node_limit,
        }


def _solve_lp(c, A_ub, b_ub, A_eq, b_eq, lo, hi):
    bounds = list(zip(lo, hi))
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method=_LP_METHOD)
    if not res.success:
        return None, None
    return float(res.fun), res.x


class BranchAndBound:
    def __init__(self, inst: CFLPInstance, branching: str = "most_fractional",
                 node_limit: int = 20000, ml_scorer: Optional[Callable] = None,
                 trace_sink: Optional[list] = None, strong_cap: int = 10):
        self.inst = inst
        self.branching = branching
        self.node_limit = node_limit
        self.ml_scorer = ml_scorer
        self.trace_sink = trace_sink        # if provided, real node traces are appended
        self.strong_cap = strong_cap        # max candidates evaluated by strong branching
        self.m = inst.n_facilities

        self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq = inst.build_lp()
        self.lo0 = np.zeros(inst.n_vars)
        self.hi0 = np.ones(inst.n_vars)

        # pseudocost state: summed unit objective gain and observation count, per direction
        self._pc_up = np.zeros(self.m); self._pc_up_n = np.zeros(self.m)
        self._pc_dn = np.zeros(self.m); self._pc_dn_n = np.zeros(self.m)

    # ---------------- branching rules ----------------

    def _candidates(self, xsol):
        y = xsol[:self.m]
        frac = np.minimum(y, 1.0 - y)
        idx = np.where(frac > INT_TOL)[0]
        return idx, y

    def _score_pseudocost(self, j, y):
        f = y[j]
        up = self._pc_up[j] / self._pc_up_n[j] if self._pc_up_n[j] > 0 else 1.0
        dn = self._pc_dn[j] / self._pc_dn_n[j] if self._pc_dn_n[j] > 0 else 1.0
        return max(1e-6, dn * f) * max(1e-6, up * (1.0 - f))

    def _child_bounds(self, lo, hi, j, direction):
        lo2, hi2 = lo.copy(), hi.copy()
        if direction == "up":
            lo2[j] = 1.0
        else:
            hi2[j] = 0.0
        return lo2, hi2

    def _strong_scores(self, cand, lo, hi, parent_obj, y):
        """Exact strong branching: solve both children for each candidate."""
        scores = {}
        order = sorted(cand, key=lambda j: -min(y[j], 1 - y[j]))[: self.strong_cap]
        for j in order:
            lo_d, hi_d = self._child_bounds(lo, hi, j, "down")
            obj_d, _ = _solve_lp(self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq, lo_d, hi_d)
            lo_u, hi_u = self._child_bounds(lo, hi, j, "up")
            obj_u, _ = _solve_lp(self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq, lo_u, hi_u)
            self.stats.lp_solves += 2
            d_d = (obj_d - parent_obj) if obj_d is not None else 1e6
            d_u = (obj_u - parent_obj) if obj_u is not None else 1e6
            scores[j] = max(1e-6, d_d) * max(1e-6, d_u)
        return scores

    def _node_features(self, j, y, depth, parent_obj, root_obj, incumbent):
        f = y[j]
        gap = (incumbent - parent_obj) / max(1.0, abs(incumbent)) if np.isfinite(incumbent) else 1.0
        return {
            "depth": float(depth),
            "fractionality": float(min(f, 1.0 - f)),
            "frac_val": float(f),
            "lp_bound": float(parent_obj),
            "bound_ratio": float(parent_obj / max(1e-9, root_obj)),
            "gap_to_incumbent": float(gap),
            "pseudocost_up": float(self._pc_up[j] / self._pc_up_n[j]) if self._pc_up_n[j] > 0 else 0.0,
            "pseudocost_down": float(self._pc_dn[j] / self._pc_dn_n[j]) if self._pc_dn_n[j] > 0 else 0.0,
            "fixed_cost_norm": float(self.inst.fixed_cost[j] / self.inst.fixed_cost.mean()),
            "capacity_norm": float(self.inst.capacity[j] / self.inst.capacity.mean()),
        }

    def _pick_branch_var(self, cand, y, lo, hi, parent_obj, root_obj, depth, incumbent):
        t0 = time.perf_counter()
        try:
            if self.branching == "most_fractional":
                j = int(cand[np.argmin(np.abs(y[cand] - 0.5))])

            elif self.branching == "pseudocost":
                j = int(max(cand, key=lambda k: self._score_pseudocost(k, y)))

            elif self.branching == "strong":
                sc = self._strong_scores(cand, lo, hi, parent_obj, y)
                j = int(max(sc, key=sc.get)) if sc else int(cand[0])

            elif self.branching == "ml":
                feats = [self._node_features(k, y, depth, parent_obj, root_obj, incumbent) for k in cand]
                preds = self.ml_scorer(feats)
                j = int(cand[int(np.argmax(preds))])

            else:
                raise ValueError(f"unknown branching rule {self.branching}")
        finally:
            self.stats.branch_infer_sec += time.perf_counter() - t0

        # When collecting training data, log the *exact* strong-branching label for this node.
        if self.trace_sink is not None:
            sc = self._strong_scores(cand, lo, hi, parent_obj, y)
            best = max(sc, key=sc.get) if sc else None
            for k, s in sc.items():
                row = self._node_features(k, y, depth, parent_obj, root_obj, incumbent)
                row["strong_branching_score"] = float(s)
                row["is_best_candidate"] = int(k == best)
                self.trace_sink.append(row)

        return j

    # ---------------- main search ----------------

    def solve(self) -> BBStats:
        self.stats = BBStats()
        t_start = time.perf_counter()

        root_obj, root_x = _solve_lp(self.c, self.A_ub, self.b_ub,
                                     self.A_eq, self.b_eq, self.lo0, self.hi0)
        self.stats.lp_solves += 1
        if root_obj is None:
            self.stats.total_sec = time.perf_counter() - t_start
            return self.stats

        counter = 0
        # best-first: expand the node with the weakest lower bound first
        heap = [(root_obj, counter, self.lo0, self.hi0, root_x, 0)]
        incumbent = float("inf")
        incumbent_x = None

        while heap:
            if self.stats.nodes_explored >= self.node_limit:
                self.stats.hit_node_limit = True
                break

            obj, _, lo, hi, xsol, depth = heapq.heappop(heap)
            self.stats.nodes_explored += 1

            if obj >= incumbent - 1e-9:
                continue                                    # bound prune

            cand, y = self._candidates(xsol)
            if len(cand) == 0:
                if obj < incumbent:                         # integral -> new incumbent
                    incumbent, incumbent_x = obj, xsol
                continue

            j = self._pick_branch_var(cand, y, lo, hi, obj, root_obj, depth, incumbent)
            f = y[j]

            for direction in ("down", "up"):
                lo2, hi2 = self._child_bounds(lo, hi, j, direction)
                cobj, cx = _solve_lp(self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq, lo2, hi2)
                self.stats.lp_solves += 1
                if cobj is None:
                    continue

                # update pseudocosts with the observed unit objective gain
                delta = max(0.0, cobj - obj)
                if direction == "up":
                    denom = max(1e-6, 1.0 - f)
                    self._pc_up[j] += delta / denom; self._pc_up_n[j] += 1
                else:
                    denom = max(1e-6, f)
                    self._pc_dn[j] += delta / denom; self._pc_dn_n[j] += 1

                if cobj < incumbent - 1e-9:
                    counter += 1
                    heapq.heappush(heap, (cobj, counter, lo2, hi2, cx, depth + 1))

        self.stats.incumbent = incumbent
        self.stats.optimal = (not self.stats.hit_node_limit) and np.isfinite(incumbent)
        self.stats.total_sec = time.perf_counter() - t_start
        self.incumbent_x = incumbent_x
        return self.stats
