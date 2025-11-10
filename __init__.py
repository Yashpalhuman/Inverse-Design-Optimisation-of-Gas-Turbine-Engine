"""Top‑level package for the two‑spool turbojet design project.

This package contains a collection of modules that together implement a
parametric cycle solver for a two‑spool turbojet engine, a few simple
stability proxies and utilities for sampling design points and
constructing surrogate models.  The goal of this project is to
capture the core thermodynamic relationships of the lecture notes in
Dr. Chetan S. Mistry's Advanced Gas Turbine Theory course and to
provide a reproducible framework for exploring design trades.

Modules
=======

- :mod:`engine_ai.cycle_solver` – Performs the step‑wise cycle
  calculations for a two‑spool turbojet using the formulas from the
  lecture slides.  This is the heart of the model.
- :mod:`engine_ai.stability_metrics` – Contains low‑order proxy
  functions that estimate compressor surge margin, rotor critical
  speed separation and thermoacoustic gain.  These functions do not
  replace detailed component models, but they enable basic
  feasibility checks.
- :mod:`engine_ai.doe` – Generates Design‑Of‑Experiments (DOE) sample
  points, runs the cycle solver on each point and records the
  resulting performance and stability metrics.
- :mod:`engine_ai.surrogate` – Provides wrappers around scikit‑learn
  regressors to train surrogate models from DOE data.
- :mod:`engine_ai.optimize` – Houses simple optimisation routines
  (e.g. NSGA‑II) to search the design space using surrogates and
  enforce stability constraints.
- :mod:`engine_ai.utils` – Common helper functions for gas
  properties, unit conversions and other reusable calculations.

The functions in these modules are intended to be called from
interactive notebooks or higher‑level optimisation scripts.  The
project is intentionally modular so that each piece can be tested and
extended independently.
"""

__all__ = [
    "cycle_solver",
    "stability_metrics",
    "doe",
    "surrogate",
    "optimize",
    "utils",
]