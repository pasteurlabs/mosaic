# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mosaic: a benchmark suite for differentiable physics solvers.

Programmatic API
----------------

Quick start::

    from mosaic import get_config

    cfg = get_config("ns-grid")        # Problem for 2-D Navier-Stokes
    print(cfg.solver_names)            # available solver backends

    # Run a single registered experiment (requires built Tesseract images):
    tags = {"exponax": "exponax:latest", ...}
    results = cfg.experiments["gradient/fd_check"].fn(cfg, tags)

Published solver images::

    from mosaic import get_solver_image, list_solvers

    list_solvers()  # ["navier-stokes-grid/exponax", ...]
    get_solver_image("navier-stokes-grid/exponax")
    # "ghcr.io/pasteurlabs/mosaic/exponax_navier_stokes_grid:..."

Experiments are written as small *kernels* decorated with
:func:`mosaic.benchmarks.core.experiment.experiment` and registered on a
:class:`Problem` via :meth:`Problem.add_experiment`. Per-suite kernels
(``fd_check``, ``param_sweep``, ``horizon_sweep_limits``, ``jacobian_svd``,
``run_agreement``, …) live under ``mosaic.benchmarks.problems.shared``.
"""

import importlib
from typing import TYPE_CHECKING

from mosaic.benchmarks.core.config import IcSpec, Problem, SolverSpec
from mosaic.benchmarks.problems import get_config

if TYPE_CHECKING:
    from mosaic.benchmarks.core.images import get_solver_image, list_solvers
    from mosaic.benchmarks.problems import PROBLEMS
    from mosaic.benchmarks.problems.shared import cost, forward, gradient, optimization

__all__ = [
    # Problem registry
    "PROBLEMS",
    "IcSpec",
    # Config dataclasses
    "Problem",
    "SolverSpec",
    "cost",
    # Evaluation suites
    "forward",
    "get_config",
    "get_solver_image",
    "gradient",
    "list_solvers",
    "optimization",
]

# The suite modules import JAX, ``PROBLEMS`` imports every problem config, and
# the image helpers import PyYAML, so they load on first access instead of with
# the package (#58).
_SUITE_MODULES = ("cost", "forward", "gradient", "optimization")
_IMAGE_FUNCTIONS = ("get_solver_image", "list_solvers")


def __getattr__(name: str) -> object:
    if name in _SUITE_MODULES:
        return importlib.import_module(f"mosaic.benchmarks.problems.shared.{name}")
    if name == "PROBLEMS":
        from mosaic.benchmarks.problems import problem_names

        return problem_names()
    if name in _IMAGE_FUNCTIONS:
        from mosaic.benchmarks.core import images

        return getattr(images, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
