"""
Held-out evaluation helpers: how often does the learned rule pick the same variable that
exact strong branching would have picked, on instances it never saw during training?
"""
import numpy as np
from typing import List

from src.milp.cflp_instance import generate_cflp
from src.milp.branch_and_bound import BranchAndBound
from src.solver_profiler.trace_logger import FEATURE_ORDER


def agreement_on_instances(brancher, seeds: List[int], n_customers: int,
                           n_facilities: int, tightness: float,
                           node_limit: int = 1500) -> float:
    """
    Replays each instance under exact strong branching, and at every node compares the
    learned model's argmax against strong branching's argmax over the same candidate set.
    """
    hits = 0
    total = 0
    for s in seeds:
        inst = generate_cflp(n_customers=n_customers, n_facilities=n_facilities,
                             seed=s, tightness=tightness)
        sink = []
        bb = BranchAndBound(inst, branching="strong", node_limit=node_limit, trace_sink=sink)
        bb.solve()

        # group logged candidate rows into nodes: a node is a maximal run sharing (depth, lp_bound)
        groups = {}
        for r in sink:
            key = (r["depth"], round(r["lp_bound"], 9))
            groups.setdefault(key, []).append(r)

        for rows in groups.values():
            if len(rows) < 2:
                continue
            X = np.array([[r[k] for k in FEATURE_ORDER] for r in rows], dtype=float)
            pred = brancher.model.predict(X)
            true_best = int(np.argmax([r["strong_branching_score"] for r in rows]))
            hits += int(int(np.argmax(pred)) == true_best)
            total += 1

    return float(hits / total) if total else 0.0
