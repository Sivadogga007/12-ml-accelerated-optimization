from src.solver_profiler.trace_logger import SolverTraceLogger
from src.ml_guidance.learned_brancher import LearnedBranchingGuidanceModel

def test_learned_brancher_scoring():
    logger = SolverTraceLogger()
    logger.generate_synthetic_strong_branching_traces(num_samples=100)

    guidance = LearnedBranchingGuidanceModel()
    guidance.train_on_strong_branching_traces(logger.get_training_dataset())

    score = guidance.predict_strong_branching_score(depth=1, lp_bound=150.0, fractional_val=0.4)
    assert isinstance(score, float)
    assert score >= 0.0

def test_select_best_branch_variable():
    guidance = LearnedBranchingGuidanceModel()
    guidance.train_on_strong_branching_traces([])

    candidates = [
        {"var_idx": 1, "depth": 2, "lp_bound": 120.0, "fractional_val": 0.45, "pseudocost_up": 10.0, "pseudocost_down": 8.0},
        {"var_idx": 2, "depth": 2, "lp_bound": 120.0, "fractional_val": 0.05, "pseudocost_up": 1.0, "pseudocost_down": 0.8}
    ]

    best_cand, score = guidance.select_best_branch_variable(candidates)
    assert best_cand in candidates
    assert score >= 0.0
