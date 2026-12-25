# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-solver exclusions for thermal-transient.

Firedrake and torch-fem run both the full and checkpointed loops. FEniCS's legacy
dolfin-adjoint only supports the full tape. FEniCSx, JAX-FEM, feax and deal.II
reject ``transient`` in their input schemas. As in thermal-mesh, deal.II also has no AD path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.benchmarks.core.config import Exclusion, ExclusionCategory
from mosaic.benchmarks.problems.thermal_mesh.exclusions import DEALII_NO_VJP

if TYPE_CHECKING:
    from mosaic.benchmarks.core.config import Problem

NO_TIME_LOOP = Exclusion(
    ExclusionCategory.NOT_IMPLEMENTED,
    "This thermal-mesh tesseract has no time loop yet: its input schema rejects "
    "the thermal-transient ``transient`` input.",
)
NO_CHECKPOINTING = Exclusion(
    ExclusionCategory.CATEGORICAL,
    "Legacy dolfin-adjoint 2019.1.0 has no checkpointing; only the full-tape run applies.",
)


def register(problem: Problem) -> None:
    """Attach per-solver exclusions; called once from ``config.py``."""
    for suite in ("forward", "gradient", "cost"):
        problem.exclude(
            suite,
            {
                "jax_fem": NO_TIME_LOOP,
                "dolfinx_heat": NO_TIME_LOOP,
                "feax": NO_TIME_LOOP,
            },
        )
    problem.exclude("forward", {"dealii_heat": NO_TIME_LOOP})
    problem.exclude("cost/temporal_cost", {"dealii_heat": NO_TIME_LOOP})
    problem.exclude("cost/vjp_cost", {"dealii_heat": DEALII_NO_VJP})
    problem.exclude("gradient", {"dealii_heat": DEALII_NO_VJP})
    for key in (
        "gradient/horizon_sweep_limits/checkpoint",
        "gradient/analytic_check/checkpoint",
    ):
        problem.exclude(key, {"fenics_heat": NO_CHECKPOINTING})
