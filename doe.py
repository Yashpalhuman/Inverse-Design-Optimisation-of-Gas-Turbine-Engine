"""Design of Experiments (DOE) utilities.

This module provides helper functions for generating random or space
filling samples in the design space and evaluating the cycle solver
on those points.  It is intentionally light weight: the heavy lifting
for Latin Hypercube sampling or Sobol sequences can be done with
external libraries if desired.  For now a simple uniform sampling is
implemented as a placeholder.
"""

from __future__ import annotations

import random
from typing import Iterable, List, Dict, Tuple
from .cycle_solver import run_cycle


def latin_hypercube_samples(
    n: int,
    bounds: Dict[str, Tuple[float, float]],
    seed: int | None = None,
) -> List[Dict[str, float]]:
    """Generate ``n`` samples in the design space using a simple Latin Hypercube method.

    Each design variable in ``bounds`` is assigned ``n`` evenly spaced
    intervals which are then randomly permuted.  This is not a full
    implementation of a space–filling design but suffices for
    generating initial training data.

    Parameters
    ----------
    n : int
        Number of samples to generate.
    bounds : Dict[str, Tuple[float, float]]
        Mapping from variable names to ``(min, max)`` bounds.
    seed : Optional[int]
        Random seed for reproducibility.

    Returns
    -------
    List[Dict[str, float]]
        A list of dictionaries containing sampled values for each design variable.
    """
    if seed is not None:
        random.seed(seed)
    samples: List[Dict[str, float]] = []
    # For each variable, create ``n`` strata and shuffle them
    strata = {var: random.sample(range(n), n) for var in bounds}
    for i in range(n):
        design: Dict[str, float] = {}
        for var, (low, high) in bounds.items():
            idx = strata[var][i]
            # Compute the fractional position within the interval
            u = (idx + random.random()) / n
            design[var] = low + u * (high - low)
        samples.append(design)
    return samples


def evaluate_samples(
    samples: Iterable[Dict[str, float]],
    fixed: Dict[str, float],
    flight: Dict[str, float],
    compute_stability: bool = True,
    baseline_powers: Dict[str, float] | None = None,
) -> List[Dict[str, object]]:
    """Run the cycle solver on a collection of designs and collect the results.

    Parameters
    ----------
    samples : Iterable[Dict[str, float]]
        An iterable of design dictionaries.
    fixed : Dict[str, float]
        Fixed component properties passed directly to :func:`run_cycle`.
    flight : Dict[str, float]
        Operating conditions passed directly to :func:`run_cycle`.
    compute_stability : bool, optional
        Whether to compute stability metrics.
    baseline_powers : Optional[Dict[str, float]]
        Pre‑computed baseline powers for stability proxies.

    Returns
    -------
    List[Dict[str, object]]
        A list of results from :func:`run_cycle` for each sample.
    """
    results: List[Dict[str, object]] = []
    for des in samples:
        res = run_cycle(des, fixed, flight, baseline_powers, compute_stability)
        results.append(res)
    return results
