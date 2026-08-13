# ML-Accelerated Optimization Under Uncertainty (Python)

An integrated machine learning & operations research optimization framework built in **Python 3.10+** (PuLP, SciPy, Scikit-Learn) implementing **Forecast-Driven Scenario Generation**, **Stochastic Facility Location**, **ML-Guided Branch-and-Bound Acceleration**, and **Sub-Millisecond Sequential RL Policy Decisioning**.

---

## Directory Structure

```
12-ml-accelerated-optimization/
├── README.md                   # Setup & execution guide
├── requirements.txt            # Python dependencies
├── src/                        # Core source code
│   ├── forecasting/
│   │   └── scenario_generator.py # Probabilistic forecast scenario generator
│   ├── stochastic/
│   │   └── forecast_stochastic_cflp.py # Forecast-driven stochastic solver
│   ├── solver_profiler/
│   │   └── trace_logger.py     # Solver search tree trace logger
│   ├── ml_guidance/
│   │   └── learned_brancher.py # Learned Branching Guidance Model
│   └── rl_sequential/
│       └── rl_policy.py        # Sequential RL routing policy
├── tests/                      # Automated pytest suite
│   ├── test_scenario_generator.py # Scenario generator unit tests
│   ├── test_forecast_stochastic.py # Forecast stochastic unit tests
│   ├── test_ml_guided_solver.py # ML guidance unit tests
│   └── test_rl_sequential.py   # RL policy unit tests
├── benchmarks/                 # Comparative benchmark runner
│   └── run_benchmark.py        # ML solver speedup & RL latency benchmark
└── docs/                       # Technical documentation
    ├── architecture.md         # Integrated hybrid ML-OR design specification
    └── benchmark_report.md     # Performance report & metrics defense matrix
```

---

## Running Test Suite

```bash
# Run pytest test suite
pytest tests/ -v
```

---

## Running Benchmarks

```bash
# Run ML-Accelerated Optimization benchmark
python3 benchmarks/run_benchmark.py
```
