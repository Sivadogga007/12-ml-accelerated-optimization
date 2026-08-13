from typing import List, Dict, Any

class SolverTraceLogger:
    """Logs Branch-and-Bound search node features and outcomes for ML training"""
    def __init__(self):
        self.traces: List[Dict[str, Any]] = []

    def log_node_decision(self, node_id: int, depth: int, lp_bound: float,
                          fractional_val: float, is_on_optimal_path: bool):
        self.traces.append({
            "node_id": node_id,
            "depth": depth,
            "lp_bound": lp_bound,
            "fractional_val": fractional_val,
            "is_on_optimal_path": 1 if is_on_optimal_path else 0
        })

    def get_training_dataset(self) -> List[Dict[str, Any]]:
        return self.traces
