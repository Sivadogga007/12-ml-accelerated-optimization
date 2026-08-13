"""
Collects branch-and-bound training traces from REAL solver runs.

At every search node the solver evaluates strong branching exactly -- both child LPs are
solved for each candidate variable -- and the resulting score becomes the supervised label
for that node's feature vector. No trace in this module is synthesised.
"""
import numpy as np
from typing import List, Dict, Any, Tuple

from src.milp.cflp_instance import generate_cflp
from src.milp.branch_and_bound import BranchAndBound

FEATURE_ORDER = [
    "depth",
    "fractionality",
    "frac_val",
    "bound_ratio",
    "gap_to_incumbent",
    "pseudocost_up",
    "pseudocost_down",
    "fixed_cost_norm",
    "capacity_norm",
]


def collect_traces_for_instance(seed: int, n_customers: int, n_facilities: int,
                                tightness: float, node_limit: int = 4000) -> List[Dict[str, Any]]:
    """Runs one instance under exact strong branching and returns its logged node traces."""
    inst = generate_cflp(n_customers=n_customers, n_facilities=n_facilities,
                         seed=seed, tightness=tightness, name=f"train_s{seed}")
    sink: List[Dict[str, Any]] = []
    bb = BranchAndBound(inst, branching="strong", node_limit=node_limit, trace_sink=sink)
    bb.solve()
    return sink


def collect_training_set(seeds: List[int], n_customers: int = 30, n_facilities: int = 15,
                         tightness: float = 0.3, node_limit: int = 4000
                         ) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Builds the (X, y) supervised dataset from real solver traces across several instances.

    Returns (X, y_log_score, n_nodes_logged). The regression target is log1p of the
    strong-branching score, which is heavily right-skewed in its raw form.
    """
    rows: List[Dict[str, Any]] = []
    for s in seeds:
        rows.extend(collect_traces_for_instance(s, n_customers, n_facilities, tightness, node_limit))

    if not rows:
        raise RuntimeError("no traces collected -- solver produced no branching nodes")

    X = np.array([[r[k] for k in FEATURE_ORDER] for r in rows], dtype=float)
    y = np.log1p(np.array([r["strong_branching_score"] for r in rows], dtype=float))
    return X, y, len(rows)


def to_feature_matrix(feature_dicts: List[Dict[str, Any]]) -> np.ndarray:
    return np.array([[fd[k] for k in FEATURE_ORDER] for fd in feature_dicts], dtype=float)
