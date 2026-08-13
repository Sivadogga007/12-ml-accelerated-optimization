# Benchmark Report: ML-Accelerated Branch-and-Bound

Every figure below is counted inside a real branch-and-bound search. Reproduce with:

```bash
PYTHONPATH=. python benchmarks/run_benchmark.py
```

## 1. Problem and Solver

Capacitated facility location, solved by a from-scratch best-first branch-and-bound
(`src/milp/branch_and_bound.py`) with LP relaxations via `scipy.optimize.linprog` (HiGHS).

The formulation deliberately omits the disaggregated linking cut `x_ij <= y_j`. That cut
would tighten the root relaxation to near-integrality and leave nothing to search; without
it the LP opens facilities fractionally and branching decisions actually matter.

| Setting | In-distribution | Out-of-distribution |
| :--- | :--- | :--- |
| Customers x Facilities | 30 x 15 | 42 x 20 |
| Capacity tightness | 0.30 | 0.55 |
| Instances | 12 train / 12 test | 8 |

## 2. Imitation Learning from Exact Strong Branching

| Metric | Value |
| :--- | ---: |
| Training instances | 12 (seeds 100–111) |
| Candidate rows logged from real B&B nodes | **4,959** |
| Trace collection time | 31.1 s |
| Model fit time | 0.4 s |
| Validation R² on log strong-branching score | 0.310 |

At every node the solver evaluates strong branching exactly — both child LPs are solved for
each candidate — and that score becomes the supervised label. A gradient-boosted regressor
then predicts it from cheap node features (depth, fractionality, bound ratio, gap to
incumbent, pseudocosts, facility cost/capacity).

## 3. Held-Out In-Distribution Results (12 unseen instances)

| Branching Rule | Nodes | Time (s) | Branch Overhead (s) | Node Reduction |
| :--- | ---: | ---: | ---: | ---: |
| Most-Fractional (baseline) | 345.2 | 0.495 | 0.0009 | 0.0% |
| Pseudocost (baseline) | 286.7 | 0.412 | 0.0014 | 16.9% |
| Strong Branching (oracle) | **224.6** | 1.600 | 1.2785 | **34.9%** |
| **Learned (imitates strong)** | 272.2 | **0.414** | 0.0224 | 21.1% |

- All four rules returned **identical optimal objectives on all 12 instances**.
- The learned rule recovers **60.5%** of strong branching's node reduction.
- Its branching overhead is **57x cheaper** than strong branching (0.022 s vs 1.279 s).

This is the whole point of the method: strong branching explores the smallest tree but is
the *slowest in wall-clock*, because it pays two child LP solves per candidate per node.
Wall-clock, not node count, is what a user experiences.

## 4. Out-of-Distribution Generalization (8 shifted instances)

| Branching Rule | Nodes | Time (s) | Node Reduction |
| :--- | ---: | ---: | ---: |
| Most-Fractional (baseline) | 366.8 | 0.912 | 0.0% |
| Pseudocost (baseline) | 329.2 | 0.815 | **10.2%** |
| Strong Branching (oracle) | 279.5 | 2.539 | 23.8% |
| Learned (imitates strong) | 355.6 | 0.907 | 3.0% |

**The learned rule degrades badly out of distribution and loses to pseudocost** — 3.0%
node reduction against pseudocost's 10.2%. Top-1 agreement with the strong-branching oracle
is 49.7% in-distribution and 59.6% out-of-distribution.

This is reported because it is the result. Learned branching is competitive on the
distribution it was trained on and is not a general replacement for a well-tuned
pseudocost rule, which costs essentially nothing and generalizes for free. The honest
comparison for any learned brancher is against pseudocost, not against most-fractional.

## 5. What changed from the previous version of this report

The earlier report claimed a **3.17x node reduction** and **2.98x net speedup**. Those came
from three literals in the benchmark script:

```python
# Simulated search tree over complex MIP instance family (25 DCs, 100 customer nodes)
unguided_nodes = 384
pseudocost_nodes = 210
ml_guided_nodes = 121
```

There was no branch-and-bound anywhere in `src/`, so "nodes explored" counted nothing. The
model was trained on `np.random.uniform(0, 1, (100, 3))` against an arbitrary threshold
rule, and the "RL policy" had no environment, reward, or value function.

The solver, the traces, the labels, and every number in this report are now real.
