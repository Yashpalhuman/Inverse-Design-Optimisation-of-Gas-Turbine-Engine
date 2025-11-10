"""Optimisation routines for the turbojet design space.

This module provides wrappers around NSGA‑II (via pymoo) and simple
objective functions for exploring trade‑offs between thrust and
specific fuel consumption.  The optimiser can operate directly on
the cycle solver or on surrogate models.

The implementation here is intentionally lightweight.  For more
advanced optimisation capabilities (e.g. Bayesian optimisation or
multi‑point constraint handling) one can integrate libraries such as
BoTorch or pygmo.
"""

from __future__ import annotations

from typing import Dict, List, Callable, Tuple
import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.termination import get_termination
from pymoo.optimize import minimize


class TurbojetProblem(Problem):
    """Multi‑objective optimisation problem for the turbojet cycle.

    The two objectives are to maximise thrust and minimise TSFC.  A
    number of constraints ensure basic feasibility (e.g. positive
    thrust) and stability margins.  Users supply a function that
    evaluates a single design and returns a dictionary with keys
    ``performance``, ``states`` and ``feasible`` (the same as
    :func:`run_cycle`).
    """
    def __init__(
        self,
        eval_func: Callable[[Dict[str, float]], Dict[str, object]],
        var_bounds: Dict[str, Tuple[float, float]],
        n_obj: int = 2,
    ):
        self.eval_func = eval_func
        self.var_names = list(var_bounds.keys())
        xl = [b[0] for b in var_bounds.values()]
        xu = [b[1] for b in var_bounds.values()]
        # Two objectives: f0 = -thrust (to maximise), f1 = TSFC (to minimise)
        super().__init__(n_var=len(var_bounds), n_obj=n_obj, n_constr=1, xl=xl, xu=xu)

    def _evaluate(self, X: np.ndarray, out: Dict[str, np.ndarray], *args, **kwargs) -> None:
        n = X.shape[0]
        F = np.zeros((n, self.n_obj))
        G = np.zeros((n, self.n_constr))
        for i in range(n):
            des = {name: X[i, j] for j, name in enumerate(self.var_names)}
            res = self.eval_func(des)
            perf = res["performance"]
            feasible = res["feasible"]
            # Objectives
            F[i, 0] = -perf["thrust_N"]  # maximise thrust
            F[i, 1] = perf["TSFC"]       # minimise TSFC
            # Constraint: design must be feasible (G <= 0)
            G[i, 0] = 0.0 if feasible else 1.0
        out["F"] = F
        out["G"] = G


def run_nsga2(
    eval_func: Callable[[Dict[str, float]], Dict[str, object]],
    var_bounds: Dict[str, Tuple[float, float]],
    pop_size: int = 50,
    n_gen: int = 50,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run a basic NSGA‑II optimisation on the turbojet design problem.

    Parameters
    ----------
    eval_func : Callable[[Dict[str, float]], Dict[str, object]]
        Function that evaluates a design and returns the cycle solver
        output.
    var_bounds : Dict[str, Tuple[float, float]]
        Bounds for the design variables.
    pop_size : int, optional
        Population size for NSGA‑II.
    n_gen : int, optional
        Number of generations to evolve.
    seed : Optional[int]
        Random seed for reproducibility.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        A tuple ``(X, F)`` where ``X`` contains the Pareto optimal
        design vectors and ``F`` contains the corresponding objective
        values.  ``F[:,0]`` is negative thrust and ``F[:,1]`` is TSFC.
    """
    problem = TurbojetProblem(eval_func, var_bounds)
    algorithm = NSGA2(pop_size=pop_size)
    termination = get_termination("n_gen", n_gen)
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        verbose=False,
    )
    # res.X and res.F contain the final population; filter feasible solutions
    feasible_mask = res.G[:, 0] <= 0.0
    X = res.X[feasible_mask]
    F = res.F[feasible_mask]
    return X, F
