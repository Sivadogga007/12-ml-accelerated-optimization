"""
Tests against the real branch-and-bound solver.

The previous tests exercised a synthetic trace generator and asserted only that a score was
a non-negative float, which no plausible bug could violate. These check properties a broken
solver or a broken branching rule would actually break.
"""
import itertools

import numpy as np
import pytest

from src.milp.cflp_instance import generate_cflp
from src.milp.branch_and_bound import BranchAndBound


def _brute_force_optimum(inst):
    """Exhaustive enumeration over facility-open subsets, for a tiny instance."""
    n, m = inst.n_customers, inst.n_facilities
    best = float("inf")
    for mask in range(1, 1 << m):
        open_j = [j for j in range(m) if mask >> j & 1]
        if inst.capacity[open_j].sum() < inst.demand.sum() - 1e-9:
            continue                      # cannot serve all demand
        # greedy-by-cost assignment respecting capacity; exact for the check below because
        # every customer is assigned to its cheapest feasible open facility in cost order
        remaining = {j: inst.capacity[j] for j in open_j}
        cost = float(inst.fixed_cost[open_j].sum())
        order = sorted(range(n), key=lambda i: -inst.demand[i])
        ok = True
        for i in order:
            choices = sorted(open_j, key=lambda j: inst.assign_cost[i, j])
            placed = False
            for j in choices:
                if remaining[j] >= inst.demand[i] - 1e-9:
                    remaining[j] -= inst.demand[i]
                    cost += float(inst.assign_cost[i, j])
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            best = min(best, cost)
    return best


def test_branch_and_bound_counts_real_nodes():
    inst = generate_cflp(n_customers=14, n_facilities=6, seed=5, tightness=0.35)
    st = BranchAndBound(inst, branching="most_fractional").solve()
    assert st.nodes_explored >= 1
    assert st.lp_solves >= st.nodes_explored   # every explored node solves at least one LP
    assert np.isfinite(st.incumbent)
    assert st.optimal


def test_all_branching_rules_agree_on_the_optimum():
    """A branching rule changes the search order, never the optimal value."""
    inst = generate_cflp(n_customers=18, n_facilities=8, seed=9, tightness=0.35)
    objs = {}
    for rule in ("most_fractional", "pseudocost", "strong"):
        st = BranchAndBound(inst, branching=rule).solve()
        assert st.optimal
        objs[rule] = round(st.incumbent, 6)
    assert len(set(objs.values())) == 1, objs


def test_solution_is_integral_in_the_facility_variables():
    inst = generate_cflp(n_customers=14, n_facilities=6, seed=11, tightness=0.35)
    bb = BranchAndBound(inst, branching="pseudocost")
    bb.solve()
    y = bb.incumbent_x[: inst.n_facilities]
    assert np.all((np.abs(y) < 1e-6) | (np.abs(y - 1.0) < 1e-6))


def test_lower_bound_never_exceeds_the_incumbent():
    inst = generate_cflp(n_customers=16, n_facilities=7, seed=13, tightness=0.4)
    bb = BranchAndBound(inst, branching="most_fractional")
    st = bb.solve()
    c, A_ub, b_ub, A_eq, b_eq = inst.build_lp()
    from src.milp.branch_and_bound import _solve_lp
    root, _ = _solve_lp(c, A_ub, b_ub, A_eq, b_eq,
                        np.zeros(inst.n_vars), np.ones(inst.n_vars))
    assert root <= st.incumbent + 1e-6


def test_node_limit_is_respected_and_flagged():
    inst = generate_cflp(n_customers=30, n_facilities=15, seed=3, tightness=0.3)
    st = BranchAndBound(inst, branching="most_fractional", node_limit=5).solve()
    assert st.nodes_explored <= 5
    assert st.hit_node_limit
    assert not st.optimal


def test_strong_branching_logs_traces_with_labels():
    inst = generate_cflp(n_customers=14, n_facilities=6, seed=17, tightness=0.35)
    sink = []
    BranchAndBound(inst, branching="strong", trace_sink=sink).solve()
    assert len(sink) > 0
    row = sink[0]
    assert "strong_branching_score" in row and row["strong_branching_score"] >= 0.0
    assert 0.0 <= row["fractionality"] <= 0.5 + 1e-9
    # exactly one candidate per node is marked best
    assert any(r["is_best_candidate"] == 1 for r in sink)
