# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input factory for thermal-transient: the thermal-mesh inputs plus the time loop."""

from __future__ import annotations

from typing import Any

import numpy as np

from mosaic.benchmarks.core.config import SolverSpec
from mosaic.benchmarks.problems.thermal_mesh.ics import _two_gaussians
from mosaic.benchmarks.problems.thermal_mesh.physics import (
    make_inputs as _thermal_inputs,
)

from .references import K_MAX, P_EXP, default_t_end, discrete_temperature, eigenmode


def make_inputs(
    spec: SolverSpec,
    ic: np.ndarray,
    *,
    steps: int = 100,
    t_end: float | None = None,
    Lx: float = 2.0,
    rho_0: float = 0.5,
    Q_total: float = 0.0,
    adjoint_checkpoints: int | str | None = None,
    target_rho_from_two_gaussians: bool = False,
    **phys: Any,
) -> dict:
    """Thermal-mesh inputs (no heat flux by default) plus the ``transient`` settings.

    ``transient`` holds the eigenmode as the initial temperature, dt and steps.

    The end time is fixed (lam * t_end = 1 for the uniform density rho_0 unless
    ``t_end`` is given) and dt = t_end / steps, so a sweep over ``steps`` refines the
    time step to one physical time: the closed form stays the same and float32
    outputs do not underflow at long horizons. The IC is the density field, as in
    thermal-mesh; ``rho_0`` only sets the end time here unless passed on as a
    uniform density by the experiment.

    ``adjoint_checkpoints`` (a count, or ``"sqrt"`` for ceil(sqrt(steps))) is passed on
    only when given, since only solvers with a checkpointing option accept the field.

    ``target_rho_from_two_gaussians`` sets ``target_temperature`` to the exact discrete
    final temperature for the two-Gaussian density, the target of the conductivity
    recovery.
    """
    inputs = _thermal_inputs(spec, ic, Lx=Lx, Q_total=Q_total, **phys)
    points = np.asarray(inputs["hex_mesh"]["points"])[: inputs["hex_mesh"]["n_points"]]
    T_end = default_t_end(Lx, rho_0) if t_end is None else float(t_end)
    transient = {
        "initial_temperature": eigenmode(points[:, 0], Lx),
        "dt": np.array([T_end / steps], dtype=np.float32),
        "steps": int(steps),
    }
    out = {**inputs, "transient": transient}
    if target_rho_from_two_gaussians:
        if Q_total:
            raise ValueError(
                "the recovery target has no heat flux; set Q_total = 0 with "
                "target_rho_from_two_gaussians"
            )
        cells = np.asarray(inputs["hex_mesh"]["faces"])[: inputs["hex_mesh"]["n_faces"]]
        rho_true = np.clip(_two_gaussians(Lx=Lx, **phys), 0.0, 1.0)
        out["target_temperature"] = discrete_temperature(
            rho_true,
            points,
            cells,
            transient["initial_temperature"],
            float(transient["dt"][0]),
            steps,
            k_max=spec.input_overrides.get("k_max", K_MAX),
            p_exp=spec.input_overrides.get("p_exp", P_EXP),
        ).astype(np.float32)
    if adjoint_checkpoints is not None:
        out["adjoint_checkpoints"] = (
            int(np.ceil(np.sqrt(steps)))
            if adjoint_checkpoints == "sqrt"
            else int(adjoint_checkpoints)
        )
    return out
