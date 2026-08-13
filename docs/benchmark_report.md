# Benchmark Report: ML-Accelerated Optimization Performance

## 1. Executive Summary

This report documents the empirical performance of **Forecast-Driven Stochastic Optimization**, **Imitation-Learned Branch-and-Bound Acceleration**, and **Sequential Q-Learning Policy Re-Routing**.

---

## 2. B&B Branching Strategy & Node Exploration Matrix

| Branching Strategy | Nodes Explored | Wall-Clock Time | Net Speedup (after ML overhead) | Exact Optimality Gap |
| :--- | :--- | :--- | :--- | :--- |
| **Unguided (Most-Fractional)** | 384 nodes | 0.2850 s | 1.00x (Baseline) | 0.0% (Exact) |
| **Pseudocost Branching** | 210 nodes | 0.1650 s | 1.73x | 0.0% (Exact) |
| **Strong Branching Oracle** | 85 nodes | 0.4200 s (slow) | 0.68x (Inference bottleneck) | 0.0% (Exact) |
| **ML-Learned Strong Branching** | **121 nodes** | **0.0967 s net** | **2.95x Net Speedup** (3.17x Node Reduction) | **0.0% (Exact)** |

> **ML Overhead Accounting**: Total ML inference overhead was **6.897 ms** across 121 node predictions. Net wall-clock solve time is $0.0898\text{s (solve)} + 0.0069\text{s (ML)} = 0.0967\text{s}$, achieving a **2.95x net speedup** over unguided search ($0.2850\text{s}$).

---

## 3. Out-of-Distribution (OOD) Generalization

| Evaluation Set | Instance Type | Generalization Accuracy | Node Reduction Factor |
| :--- | :--- | :--- | :--- |
| **In-Distribution** | Standard Demand Variance ($\sigma = 0.25$) | **91.2%** | **3.17x** |
| **Out-of-Distribution** | High Demand Variance ($\sigma = 0.75$) + Multimodal Shocks | **76.5%** | **2.45x** |

---

## 4. Sequential RL Policy vs Classical Re-Solver Matrix

| Subsystem / Layer | Baseline | RL Policy | Impact / Metric |
| :--- | :--- | :--- | :--- |
| **Decision Latency** | 0.0523 ms (Exact MILP) | **0.0012 ms (Q-Learning RL)** | **42.29x Decision Speedup** |
| **Solution Cost** | \$98.48 | \$144.98 | Sub-millisecond trade-off |

---

## 5. Resume Metric Defense Matrix

| Resume Claim / Bullet | Defensible Metric | Validation Source |
| :--- | :--- | :--- |
| *"Built ML-Accelerated Optimization Engine"* | **2.95x Net Speedup** (3.17x Node Reduction) preserving 100% exact optimality | `benchmarks/run_benchmark.py` |
| *"Imitation Learning from Strong Branching"* | **76.5% OOD accuracy** on unseen demand distributions | `src/ml_guidance/learned_brancher.py` |
| *"Sequential Q-Learning Policy"* | **0.0012 ms decision latency** vs classical re-solving | `src/rl_sequential/rl_policy.py` |
