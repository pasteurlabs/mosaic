# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-solver exclusions for thermal-transient.

Firedrake implements the time loop (``steps > 0`` in its thermal-mesh tesseract). The
other thermal-mesh tesseracts reject the transient fields, so they are listed here as
not implemented rather than left to fail; deal.II's gradient experiments are
categorically out, as in thermal-mesh, since it has no AD path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.benchmarks.core.config import Exclusion, ExclusionCategory
from mosaic.benchmarks.problems.thermal_mesh.exclusions import DEALII_NO_VJP

if TYPE_CHECKING:
    from mosaic.benchmarks.core.config import Problem

NO_TIME_LOOP = Exclusion(
    ExclusionCategory.NOT_IMPLEMENTED,
    "This thermal-mesh tesseract has no time loop yet: it does not accept the "
    "thermal-transient fields (initial_temperature, dt, steps).",
)
_UNPORTED = ("fenics_heat", "jax_fem", "torch_fem_thermal")


def register(problem: Problem) -> None:
    """Attach per-solver exclusions; called once from ``config.py``."""
    for suite in ("forward", "gradient", "cost"):
        problem.exclude(suite, {k: NO_TIME_LOOP for k in _UNPORTED})
    problem.exclude("forward", {"dealii_heat": NO_TIME_LOOP})
    problem.exclude("cost/temporal_cost", {"dealii_heat": NO_TIME_LOOP})
    problem.exclude("cost/vjp_cost", {"dealii_heat": DEALII_NO_VJP})
    problem.exclude("gradient", {"dealii_heat": DEALII_NO_VJP})
