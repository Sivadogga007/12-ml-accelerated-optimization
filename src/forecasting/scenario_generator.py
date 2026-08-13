import numpy as np
from typing import List, Dict, Tuple

class ForecastScenarioGenerator:
    """Generates demand scenarios with explicit uncertainty representations from ML forecasts"""
    def __init__(self, base_demands: List[float], uncertainty_std: float = 0.20):
        self.base_demands = base_demands
        self.uncertainty_std = uncertainty_std

    def generate_scenarios(self, num_scenarios: int = 10, seed: int = 42) -> List[List[float]]:
        np.random.seed(seed)
        scenarios = []
        for _ in range(num_scenarios):
            # Sample demand realizations from normal predictive distribution
            draws = np.random.normal(loc=1.0, scale=self.uncertainty_std, size=len(self.base_demands))
            scen = [max(1.0, float(d * m)) for d, m in zip(self.base_demands, draws)]
            scenarios.append(scen)
        return scenarios

    def get_point_forecast(self) -> List[float]:
        return [float(d) for d in self.base_demands]
