"""
ML-accelerated branch-and-bound benchmark.

Everything reported below is measured inside a real branch-and-bound search over
capacitated facility location instances. Node counts come from the solver's own counter,
not from a table.
"""
import numpy as np

from src.milp.cflp_instance import generate_cflp
from src.milp.branch_and_bound import BranchAndBound
from src.ml_guidance.learned_brancher import LearnedStrongBrancher
from src.solver_profiler.collect_eval import agreement_on_instances

TRAIN_SEEDS = list(range(100, 112))
TEST_SEEDS = list(range(200, 212))
OOD_SEEDS = list(range(300, 308))

IN_DIST = dict(n_customers=30, n_facilities=15, tightness=0.3)
OOD_DIST = dict(n_customers=42, n_facilities=20, tightness=0.55)

RULES = ["most_fractional", "pseudocost", "strong", "ml"]
LABEL = {
    "most_fractional": "Most-Fractional (baseline)",
    "pseudocost":      "Pseudocost (baseline)",
    "strong":          "Strong Branching (oracle)",
    "ml":              "Learned (imitates strong)",
}


def evaluate(brancher, seeds, dist, node_limit=40000):
    out = {r: {"nodes": [], "time": [], "overhead": [], "obj": []} for r in RULES}
    for s in seeds:
        inst = generate_cflp(seed=s, **dist)
        for r in RULES:
            bb = BranchAndBound(inst, branching=r, node_limit=node_limit,
                                ml_scorer=brancher.score_candidates if r == "ml" else None)
            st = bb.solve()
            out[r]["nodes"].append(st.nodes_explored)
            out[r]["time"].append(st.total_sec)
            out[r]["overhead"].append(st.branch_infer_sec)
            out[r]["obj"].append(round(st.incumbent, 4))
    return out


def report(title, res, seeds):
    print(f"\n{title}")
    print(f"{'Branching Rule':<28} | {'Nodes':>8} | {'Time (s)':>9} | {'Branch OH':>10} | {'vs base':>8}")
    print("-" * 78)
    base_nodes = np.mean(res["most_fractional"]["nodes"])
    for r in RULES:
        n = np.mean(res[r]["nodes"]); t = np.mean(res[r]["time"]); oh = np.mean(res[r]["overhead"])
        red = (1.0 - n / base_nodes) * 100.0
        print(f"{LABEL[r]:<28} | {n:8.1f} | {t:9.3f} | {oh:10.4f} | {red:7.1f}%")

    # correctness: every rule must return the same optimal objective on every instance
    ref = res["most_fractional"]["obj"]
    same = all(res[r]["obj"] == ref for r in RULES)
    print(f"\n  Optimality agreement across all {len(RULES)} rules on {len(seeds)} instances: "
          f"{'IDENTICAL' if same else 'MISMATCH'}")
    return base_nodes


def main():
    print("=" * 78)
    print("   ML-ACCELERATED BRANCH-AND-BOUND -- CAPACITATED FACILITY LOCATION")
    print("=" * 78)
    print(f"In-distribution : {IN_DIST['n_customers']} customers x {IN_DIST['n_facilities']} facilities, "
          f"tightness {IN_DIST['tightness']}")
    print(f"Out-of-dist     : {OOD_DIST['n_customers']} customers x {OOD_DIST['n_facilities']} facilities, "
          f"tightness {OOD_DIST['tightness']}")

    print("\n1. IMITATION LEARNING FROM EXACT STRONG BRANCHING")
    print("-" * 78)
    brancher = LearnedStrongBrancher()
    st = brancher.fit_from_solver_traces(seeds=TRAIN_SEEDS, **IN_DIST)
    print(f"  Training instances        : {st['training_instances']} (seeds {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]})")
    print(f"  Candidate rows logged     : {st['candidate_rows']} (from real B&B nodes)")
    print(f"  Trace collection time     : {st['trace_collection_sec']} s")
    print(f"  Model fit time            : {st['fit_sec']} s")
    print(f"  Validation R^2 on log score: {st['val_r2']}")

    print("\n2. HELD-OUT IN-DISTRIBUTION EVALUATION")
    res = evaluate(brancher, TEST_SEEDS, IN_DIST)
    report(f"   Seeds {TEST_SEEDS[0]}-{TEST_SEEDS[-1]} ({len(TEST_SEEDS)} instances, none seen in training)",
           res, TEST_SEEDS)

    ml_n = np.mean(res["ml"]["nodes"]); sb_n = np.mean(res["strong"]["nodes"])
    mf_n = np.mean(res["most_fractional"]["nodes"]); pc_n = np.mean(res["pseudocost"]["nodes"])
    ml_oh = np.mean(res["ml"]["overhead"]); sb_oh = np.mean(res["strong"]["overhead"])
    recovered = (mf_n - ml_n) / (mf_n - sb_n) * 100.0 if (mf_n - sb_n) > 0 else float("nan")

    print(f"\n  Node reduction recovered vs strong branching : {recovered:.1f}%")
    print(f"  Branching overhead vs strong branching       : {sb_oh/max(1e-9, ml_oh):.0f}x cheaper")
    print(f"  Learned vs pseudocost (nodes)                : {ml_n:.1f} vs {pc_n:.1f}")

    print("\n3. TOP-1 AGREEMENT WITH THE STRONG-BRANCHING ORACLE (held-out nodes)")
    print("-" * 78)
    agr_in = agreement_on_instances(brancher, TEST_SEEDS[:6], **IN_DIST)
    agr_ood = agreement_on_instances(brancher, OOD_SEEDS[:4], **OOD_DIST)
    print(f"  In-distribution  : {agr_in*100:.1f}% of nodes pick the same variable as strong branching")
    print(f"  Out-of-distribution: {agr_ood*100:.1f}%")

    print("\n4. OUT-OF-DISTRIBUTION GENERALIZATION (larger, less tightly capacitated)")
    res_ood = evaluate(brancher, OOD_SEEDS, OOD_DIST)
    report(f"   Seeds {OOD_SEEDS[0]}-{OOD_SEEDS[-1]} ({len(OOD_SEEDS)} instances, shifted distribution)",
           res_ood, OOD_SEEDS)

    print("\n" + "=" * 78)
    print("READING THE RESULT")
    print("-" * 78)
    print("  Strong branching explores the smallest tree but is the slowest in wall-clock:")
    print("  it pays two child LP solves per candidate per node. The learned rule is trained")
    print("  to reproduce its decisions from cheap features, keeping most of the node")
    print("  reduction while costing a single batched model call per node.")
    print("  The honest comparison is against pseudocost, not against most-fractional --")
    print("  pseudocost is already a strong, essentially free heuristic.")
    print("=" * 78)


if __name__ == "__main__":
    main()
