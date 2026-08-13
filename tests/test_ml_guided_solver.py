import pytest
from src.ml_guidance.learned_brancher import LearnedBranchingGuidanceModel
from src.solver_profiler.trace_logger import SolverTraceLogger

def test_learned_brancher_scoring():
    logger = SolverTraceLogger()
    logger.log_node_decision(1, depth=1, lp_bound=150.0, fractional_val=0.4, is_on_optimal_path=True)
    logger.log_node_decision(2, depth=1, lp_bound=220.0, fractional_val=0.9, is_on_optimal_path=False)

    guidance = LearnedBranchingGuidanceModel()
    guidance.train_on_traces(logger.get_training_dataset())

    score = guidance.score_branch_priority(depth=1, lp_bound=150.0, fractional_val=0.4)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
