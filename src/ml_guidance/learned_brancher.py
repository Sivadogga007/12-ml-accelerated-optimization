"""
Imitation learning of the strong-branching rule.

Strong branching selects excellent variables but pays two child LP solves per candidate
per node, which usually costs more wall-clock than the smaller tree saves. The standard
remedy -- and the one implemented here -- is to regress the strong-branching score from
cheap node features and use the regressor at search time.

Training labels come from real solver traces (see solver_profiler.trace_logger); nothing
is synthesised.
"""
import time
import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

from src.solver_profiler.trace_logger import (
    collect_training_set, to_feature_matrix, FEATURE_ORDER,
)


class LearnedStrongBrancher:
    def __init__(self, n_estimators: int = 120, max_depth: int = 3, random_state: int = 42):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=0.1, random_state=random_state,
        )
        self.is_trained = False
        self.train_stats: Dict[str, Any] = {}

    def fit_from_solver_traces(self, seeds: List[int], n_customers: int = 30,
                               n_facilities: int = 15, tightness: float = 0.3,
                               val_frac: float = 0.2) -> Dict[str, Any]:
        t0 = time.perf_counter()
        X, y, n_nodes = collect_training_set(seeds, n_customers, n_facilities, tightness)
        collect_sec = time.perf_counter() - t0

        # split by row order; traces are appended instance-by-instance so the tail is a
        # held-out set of *later* instances rather than a random shuffle of the same trees
        split = int(len(X) * (1.0 - val_frac))
        Xtr, Xva, ytr, yva = X[:split], X[split:], y[:split], y[split:]

        t1 = time.perf_counter()
        self.model.fit(Xtr, ytr)
        fit_sec = time.perf_counter() - t1
        self.is_trained = True

        self.train_stats = {
            "training_instances": len(seeds),
            "candidate_rows": int(len(X)),
            "trace_collection_sec": round(collect_sec, 2),
            "fit_sec": round(fit_sec, 2),
            "val_r2": round(float(r2_score(yva, self.model.predict(Xva))), 4) if len(Xva) else None,
        }
        return self.train_stats

    def score_candidates(self, feature_dicts: List[Dict[str, Any]]) -> np.ndarray:
        """Batch-scores every candidate at a node. Used as the `ml_scorer` callback."""
        if not self.is_trained:
            raise RuntimeError("brancher used before training")
        return self.model.predict(to_feature_matrix(feature_dicts))

    def top1_agreement(self, seeds: List[int], n_customers: int, n_facilities: int,
                       tightness: float) -> Optional[float]:
        """
        Fraction of nodes where the model's argmax equals strong branching's argmax,
        measured on instances the model never trained on.
        """
        from src.solver_profiler.collect_eval import agreement_on_instances
        return agreement_on_instances(self, seeds, n_customers, n_facilities, tightness)
