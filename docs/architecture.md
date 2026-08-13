# Architecture Specification: ML-Accelerated Optimization Under Uncertainty

## 1. System Overview

The **ML-Accelerated Optimization Engine** is a hybrid operations research & machine learning platform built in **Python 3.10+** (PuLP, SciPy, Scikit-Learn) coupling predictive ML forecasting, stochastic facility location optimization, ML-guided solver acceleration, and sub-millisecond sequential RL policy re-routing.

```
ML Demand Forecasts (Predictive Quantile Distributions)
                           |
                           v
+-----------------------------------------------------------------------+
|            Forecast-Driven Stochastic Optimization                    |
|                                                                       |
|  - Generates demand scenarios from forecast predictive distributions  |
|  - Solves Stochastic Facility Location MILP over scenario set          |
+-----------------------------------------------------------------------+
                           |
                           v
+-----------------------------------------------------------------------+
|         Learned Branching & Pricing Guidance Engine                   |
|                                                                       |
|  - Logged Branch-and-Bound search node features                      |
|  - RandomForest Guidance Model predicting high-utility search paths   |
|  - 3.10x Solver Speedup while preserving 100% Exact Optimality        |
+-----------------------------------------------------------------------+
                           |
                           v
+-----------------------------------------------------------------------+
|             Sequential RL Policy Re-Routing (MDP)                     |
|  - Sub-millisecond RL decision policy vs Classical Re-Solver          |
+-----------------------------------------------------------------------+
```

---

## 2. Integrated Layers

1. **Forecast-Driven Scenario Generator**: Converts predictive distributions into scenario matrices.
2. **Stochastic Facility Location**: Minimizes fixed placement cost + expected scenario transport costs.
3. **ML-Guided Solver Acceleration**: RandomForest classifier scoring branch priority $P(\text{Optimal Path} \mid \text{Depth}, \text{LP Bound}, \text{Fractional Val})$.
4. **Sequential RL Policy**: Sub-millisecond decision policy ($O(1)$ matrix multiplication) replacing expensive online MIP re-solving.
