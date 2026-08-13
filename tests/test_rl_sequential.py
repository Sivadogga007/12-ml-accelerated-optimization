import pytest
from src.rl_sequential.rl_policy import SequentialRLRoutingPolicy

def test_rl_sequential_latency():
    policy = SequentialRLRoutingPolicy()
    res = policy.evaluate_policy_vs_classical(num_episodes=10)

    assert res["rl_mean_latency_ms"] >= 0.0
    assert res["classical_mean_latency_ms"] >= 0.0
    assert res["latency_speedup_factor"] > 0.0
