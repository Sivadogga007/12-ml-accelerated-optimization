import pulp
import numpy as np
from typing import List, Dict, Any

class ForecastStochasticCFLPSolver:
    """Solves Stochastic Facility Location using Forecast-Driven Scenarios"""
    def __init__(self, dc_costs: List[float], dc_capacities: List[float],
                 transport_costs: np.ndarray, scenarios: List[List[float]]):
        self.dc_costs = dc_costs
        self.dc_capacities = dc_capacities
        self.transport_costs = transport_costs # Shape: (num_dcs, num_cust)
        self.scenarios = scenarios
        self.num_dcs = len(dc_costs)
        self.num_cust = len(scenarios[0])
        self.num_scenarios = len(scenarios)

    def solve(self) -> Dict[str, Any]:
        prob = pulp.LpProblem("Forecast_Stochastic_CFLP", pulp.LpMinimize)

        y = pulp.LpVariable.dicts("open_dc", range(self.num_dcs), cat=pulp.LpBinary)
        w = pulp.LpVariable.dicts("flow_dc_cust", ((j, k, s) for j in range(self.num_dcs) for k in range(self.num_cust) for s in range(self.num_scenarios)), lowBound=0.0)

        fixed_cost = pulp.lpSum(self.dc_costs[j] * y[j] for j in range(self.num_dcs))
        
        prob_scen = 1.0 / self.num_scenarios
        expected_transport = pulp.lpSum(
            prob_scen * pulp.lpSum(self.transport_costs[j, k] * w[j, k, s] for j in range(self.num_dcs) for k in range(self.num_cust))
            for s in range(self.num_scenarios)
        )

        prob += fixed_cost + expected_transport

        for s in range(self.num_scenarios):
            scen_demands = self.scenarios[s]
            for k in range(self.num_cust):
                prob += pulp.lpSum(w[j, k, s] for j in range(self.num_dcs)) == scen_demands[k]

            for j in range(self.num_dcs):
                prob += pulp.lpSum(w[j, k, s] for k in range(self.num_cust)) <= self.dc_capacities[j] * y[j]

        solver = pulp.PULP_CBC_CMD(msg=False)
        prob.solve(solver)

        opened_dcs = [j for j in range(self.num_dcs) if pulp.value(y[j]) and pulp.value(y[j]) > 0.5]
        return {
            "status": "Optimal",
            "expected_cost": float(pulp.value(prob.objective) or 0.0),
            "opened_dcs": opened_dcs
        }
