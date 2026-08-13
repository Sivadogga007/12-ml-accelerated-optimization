import pytest
import numpy as np
from src.forecasting.scenario_generator import ForecastScenarioGenerator
from src.stochastic.forecast_stochastic_cflp import ForecastStochasticCFLPSolver

def test_forecast_stochastic_solver():
    base_demands = [15.0, 25.0, 35.0, 20.0]
    gen = ForecastScenarioGenerator(base_demands)
    scenarios = gen.generate_scenarios(num_scenarios=4)

    dc_costs = [500.0, 600.0, 700.0]
    dc_capacities = [100.0, 100.0, 100.0]
    transport_costs = np.array([
        [10.0, 20.0, 15.0, 25.0],
        [20.0, 10.0, 25.0, 15.0],
        [15.0, 25.0, 10.0, 20.0]
    ])

    solver = ForecastStochasticCFLPSolver(dc_costs, dc_capacities, transport_costs, scenarios)
    res = solver.solve()

    assert res["status"] == "Optimal"
    assert res["expected_cost"] > 0.0
    assert len(res["opened_dcs"]) > 0
