import pytest
from src.forecasting.scenario_generator import ForecastScenarioGenerator

def test_scenario_generator():
    base_demands = [10.0, 20.0, 30.0]
    gen = ForecastScenarioGenerator(base_demands, uncertainty_std=0.15)

    scenarios = gen.generate_scenarios(num_scenarios=5)
    assert len(scenarios) == 5
    assert len(scenarios[0]) == 3
    assert gen.get_point_forecast() == base_demands
