"""
Capacitated Facility Location instances and their LP relaxation, expressed in the
scipy.optimize.linprog matrix form.

Formulation (deliberately the *weak* aggregated linking form):

    min  sum_j f_j y_j + sum_ij c_ij x_ij
    s.t. sum_j x_ij            = 1        for every customer i     (assignment)
         sum_i d_i x_ij - K_j y_j <= 0    for every facility j     (capacity + linking)
         0 <= x_ij <= 1,  y_j in {0,1}

The disaggregated cut x_ij <= y_j is intentionally omitted. It would tighten the root
relaxation to near-integrality and leave nothing for branch-and-bound to do; without it
the LP opens facilities fractionally and real search is required.
"""
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class CFLPInstance:
    n_customers: int
    n_facilities: int
    fixed_cost: np.ndarray      # (m,)
    assign_cost: np.ndarray     # (n, m)
    demand: np.ndarray          # (n,)
    capacity: np.ndarray        # (m,)
    name: str = "cflp"

    @property
    def n_vars(self) -> int:
        # decision vector layout: [ y_0..y_{m-1} | x_00..x_{n-1,m-1} ]
        return self.n_facilities + self.n_customers * self.n_facilities

    def build_lp(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n, m = self.n_customers, self.n_facilities
        nv = self.n_vars

        c = np.zeros(nv)
        c[:m] = self.fixed_cost
        c[m:] = self.assign_cost.reshape(-1)

        # assignment equalities: each customer fully served
        A_eq = np.zeros((n, nv))
        for i in range(n):
            A_eq[i, m + i * m: m + (i + 1) * m] = 1.0
        b_eq = np.ones(n)

        # capacity + linking inequalities
        A_ub = np.zeros((m, nv))
        for j in range(m):
            A_ub[j, j] = -self.capacity[j]
            for i in range(n):
                A_ub[j, m + i * m + j] = self.demand[i]
        b_ub = np.zeros(m)

        return c, A_ub, b_ub, A_eq, b_eq


def generate_cflp(n_customers: int = 30, n_facilities: int = 15, seed: int = 0,
                  tightness: float = 0.78, name: str = "cflp") -> CFLPInstance:
    """
    Euclidean CFLP generator.

    `tightness` is the ratio of total demand to total capacity. Values near 1 make the
    capacity constraints bind hard and force deeper search; low values make the problem
    nearly uncapacitated and easy.
    """
    rng = np.random.default_rng(seed)

    cust_xy = rng.uniform(0, 100, size=(n_customers, 2))
    fac_xy = rng.uniform(0, 100, size=(n_facilities, 2))
    assign_cost = np.linalg.norm(cust_xy[:, None, :] - fac_xy[None, :, :], axis=2)

    demand = rng.uniform(5.0, 25.0, size=n_customers)
    total_demand = demand.sum()
    capacity = rng.uniform(0.8, 1.2, size=n_facilities)
    capacity = capacity / capacity.sum() * (total_demand / tightness)

    # Fixed costs scaled to be comparable to assignment costs, so opening decisions matter.
    fixed_cost = rng.uniform(0.8, 1.6, size=n_facilities) * assign_cost.mean() * n_customers / n_facilities * 1.4

    return CFLPInstance(
        n_customers=n_customers,
        n_facilities=n_facilities,
        fixed_cost=fixed_cost,
        assign_cost=assign_cost,
        demand=demand,
        capacity=capacity,
        name=name,
    )
