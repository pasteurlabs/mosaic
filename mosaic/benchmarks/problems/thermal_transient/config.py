# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quasi-2D transient heat conduction with a closed-form reference (mosaic#375 idea 4).

The thermal-mesh slab, solvers and SIMP material, with a time loop: the density
is uniform, there is no heat flux or source, and the initial temperature is the
eigenmode sin(pi x / (2 Lx)) of the cold-left-face, insulated-elsewhere slab, so the
temperature decays as exp(-lam t) in closed form (:mod:`.references`). The output
is J = sum over nodes of T(t_end)^2 (``identification_error`` with a zero target).

The point of the problem is the time axis that thermal-mesh does not have: a
sweep over the number of steps to a fixed end time exposes how each solver's
reverse mode stores the forward pass (a full tape grows with the step count;
checkpointing grows far more slowly, trading memory for recomputation), with
references that do not depend on the peers:

- the exact discrete solution of the scheme every solver implements here (trilinear
  hexahedra, backward Euler), for the forward value and for the gradient along a
  uniform change in density, so their error is the solver's alone;
- the continuum solution, for the forward value against mesh refinement.

Meshes use nx a power of two so that the node coordinates are exact in float32;
otherwise the discrete reference is exact only to about 1e-7.
"""

from __future__ import annotations

from mosaic.benchmarks.core.config import Problem, SolverSpec, discover_solvers
from mosaic.benchmarks.core.status_checks import (
    max_error,
    max_final_ratio,
    max_peer_k,
    max_rel_err,
    median_k,
    min_cosine,
    min_order,
    rel_err_peer_outlier,
)
from mosaic.benchmarks.core.utils import l2_error_rel
from mosaic.benchmarks.problems.shared.cost import temporal_cost, vjp_cost
from mosaic.benchmarks.problems.shared.forward import agreement
from mosaic.benchmarks.problems.shared.gradient import (
    analytic_param_check,
    fd_check,
    horizon_sweep_limits,
)
from mosaic.benchmarks.problems.shared.plots.cost import plot_cost
from mosaic.benchmarks.problems.shared.plots.forward import plot_agreement
from mosaic.benchmarks.problems.shared.plots.gradient import (
    plot_analytic_check,
    plot_fd_check,
    plot_horizon_sweep_limits,
)
from mosaic.benchmarks.problems.shared.plots.ics import plot_ic
from mosaic.benchmarks.problems.shared.plots.solver_styles import apply_styles
from mosaic.benchmarks.problems.thermal_mesh.ics import (
    _random,
    _two_gaussians,
    _uniform,
)
from mosaic.benchmarks.problems.thermal_mesh.optimization import conductivity_recovery
from mosaic.benchmarks.problems.thermal_mesh.plots import plot_conductivity_recovery

from .exclusions import register as _register_exclusions
from .physics import make_inputs
from .references import (
    K_MAX,
    P_EXP,
    continuum_output,
    discrete_dloss_drho_uniform,
    discrete_output,
)

_TESSERACT_SLUG = "thermal-mesh"

_SOLVERS: dict[str, SolverSpec] = discover_solvers(_TESSERACT_SLUG)
apply_styles(_SOLVERS)
for _key in ("fenics_heat", "dealii_heat", "firedrake_heat", "torch_fem_thermal"):
    if _key in _SOLVERS:
        _SOLVERS[_key].input_overrides = {"k_max": K_MAX, "p_exp": P_EXP}

problem = Problem(
    name="thermal-transient",
    category_label="Heat transfer",
    description=(
        "**How does reverse mode cope with a long time horizon?** A slab cools from a "
        "single eigenmode, so the temperature and its sensitivity to the conductivity "
        "are known in closed form at every time. Sweeping the number of backward Euler "
        "steps to a fixed end time shows how each solver's reverse mode stores the "
        "forward pass: a full tape grows with the number of steps, checkpointing trades "
        "that memory for recomputation. The end time is fixed and only the step count "
        "grows, and diffusion is contractive, so the gradient stays well conditioned at "
        "every step count and a failure here comes from memory or the differentiation "
        "strategy rather than from the physics. The optimization experiment fits the "
        "density to the temperature that a two-Gaussian density gives after 100 "
        "steps, with every gradient taken through the whole time loop."
    ),
    bc_description=(
        "The thermal-mesh slab $[0,2]\\times[0,1]$ (one HEX8 layer, $L_z = L_x/n_x$), "
        "uniform density $\\rho_0 = 0.5$ with SIMP conductivity $k(\\rho_0)$, unit heat "
        "capacity with a consistent (not lumped) mass matrix. Dirichlet $T=0$ at $x=0$, "
        "all other faces insulated, no heat flux or "
        "source. Initial temperature $T_0 = \\sin(\\pi x / 2L_x)$, so "
        "$T = T_0\\,e^{-\\lambda t}$ with $\\lambda = k (\\pi/2L_x)^2$; the end time is "
        "$t_\\text{end} = 1/\\lambda$ and $dt = t_\\text{end}/\\text{steps}$. Output: "
        "$J = \\sum_\\text{nodes} T(t_\\text{end})^2$."
    ),
    tesseract_dir=_TESSERACT_SLUG,
    output_key="identification_error",
    ic_key="rho",
    solvers=list(_SOLVERS.values()),
    make_inputs=make_inputs,
    error_fn=l2_error_rel,
    domain_extent=2.0,
    resolution_key="nx",
    status_checks={
        "forward": [median_k(3.0, floor=1e-5)],
        "cost": [max_peer_k(20.0)],
        # Peer checks cannot single out a wrong solver when only one or two run, so each
        # check also has an absolute bound (measured: 1.4e-5 median at the best step size).
        "gradient/fd_check": [
            min_cosine(0.99),
            rel_err_peer_outlier(50.0),
            max_rel_err(1e-2),
        ],
        # Tighter than the 0.5 of the other problems: from the uniform start, any
        # gradient with roughly the right signs halves the misfit in one step (in
        # numpy runs, one with its cells in reversed order stops between 0.03 and
        # 0.2). The exact gradient stops at a local minimum at 1.8e-4 of the initial
        # misfit, in float64 too (CI: 1.8e-4 on Firedrake and FEniCS).
        "optimization": [max_final_ratio(1e-2)],
    },
)

problem.add_ic(
    "uniform",
    fn=_uniform,
    description="Uniform density $\\rho_0$, the setting in which the closed forms hold.",
    plot_params={"rho_0": 0.5, "nx": 16, "ny": 8, "nz": 1},
    plot=plot_ic,
)
problem.add_ic(
    "random",
    fn=_random,
    description=(
        "Gaussian-noise density around $\\rho_0 = 0.5$, for the finite-difference check "
        "(per-cell sensitivities that are not all equal)."
    ),
    plot_params={"rho_0": 0.5, "noise": 0.3, "nx": 16, "ny": 8, "nz": 1, "seed": 0},
    plot=plot_ic,
)
problem.add_ic(
    "two_gaussians",
    fn=_two_gaussians,
    description=(
        "Two Gaussian bumps in density at $(0.3 L_x, 0.5 L_y)$ and $(0.7 L_x, 0.5 L_y)$, "
        "the true density of the conductivity recovery."
    ),
    plot_params={"nx": 16, "ny": 8, "nz": 1},
    plot=plot_ic,
)

_SLAB = {"nz": 1, "Lx": 2.0, "Ly": 1.0, "rho_0": 0.5}

# The default sweep stops at 1e4 steps so that each solver's whole problem stays inside
# mosaic#375's CI budget (about 30 minutes per solver). On standard GitHub runners, 1e4
# steps already separates Firedrake's full tape (921 to 923 MiB) from Revolve (391 to
# 396 MiB), while one 1e5-step gradient takes 22 to 48 minutes. Appending 100000 runs the
# top of the sweep (6568 to 6579 MiB for the tape, 993 to 996 MiB for Revolve), beyond
# that budget.
_HORIZON_STEPS = [10, 100, 1000, 10000]

# Forward
problem.add_experiment(
    "forward/agreement",
    agreement,
    plot_description=(
        "$J$ against the number of steps to a fixed end time, scored against the exact "
        "solution of the discrete scheme (trilinear hexahedra, backward Euler)."
    ),
    ic={"name": "uniform", "seed": 0},
    physics={**_SLAB, "nx": 16, "steps": [10, 100, 1000]},
    reference=discrete_output,
    plot=plot_agreement,
    # Against the exact discrete solution the error is float32 round-off (measured
    # 1e-8 to 2e-8), so an absolute bound singles out a wrong solver even when only one
    # or two run.
    status_check=[median_k(3.0, floor=1e-5), max_error(1e-6)],
)
problem.add_experiment(
    "forward/baseline",
    agreement,
    plot_description=(
        "$J$ against mesh resolution $N$ at $10^4$ steps, scored against the continuum "
        "solution (its error is the scheme's spatial and temporal error)."
    ),
    ic={"name": "uniform", "seed": 0},
    # 1e4 steps keeps the time error below the spatial error up to N = 32, so the
    # observed order is the spatial one (2.0 to 2.3). At 1e3 steps the two cancel
    # between N = 16 and 32 and the last observed order drops to 0.02.
    physics={**_SLAB, "N": [4, 8, 16, 32], "steps": 10000},
    reference=continuum_output,
    plot=plot_agreement,
    # min_order gates this experiment when too few solvers run for the peer check to
    # fire. It holds up to N = 32 at 1e4 steps; a finer N also needs more steps.
    status_check=[median_k(3.0, floor=1e-5), min_order(1.8)],
)

# Gradient
problem.add_experiment(
    "gradient/fd_check",
    fd_check,
    plot_description=(
        "FD gradient error vs step size, AD/FD direction cosine and gradient fields for "
        "a random density, 50 steps."
    ),
    ic={"name": "random", "seed": 0},
    physics={**_SLAB, "nx": 8, "steps": 50},
    fd={"eps_values": [1e-1, 1e-2, 1e-3, 1e-4], "n_dirs": 6},
    plot=plot_fd_check,
)
problem.add_experiment(
    # Named analytic_check so the status classifier reads its per-step errors
    # (core/status.py routes only analytic_check and analytic_check_nu).
    "gradient/analytic_check",
    analytic_param_check,
    plot_description=(
        "Relative error of the gradient of $J^2$ summed over the cells (the derivative "
        "along a uniform change in density) against its exact value for the discrete "
        "scheme, over the number of steps, with the full tape and with checkpointing: "
        "the differentiation error alone."
    ),
    ic={"name": "uniform", "seed": 0},
    runs=[
        {
            "name": "tape",
            "physics": {**_SLAB, "nx": 16, "steps": [10, 100, 1000]},
        },
        {
            "name": "checkpoint",
            "physics": {
                **_SLAB,
                "nx": 16,
                "steps": [10, 100, 1000],
                "adjoint_checkpoints": "sqrt",
            },
        },
    ],
    wrt="rho",
    reference=discrete_dloss_drho_uniform,
    plot=plot_analytic_check,
    # Provisional, measured on Firedrake (2e-9 to 2.3e-8, float32 round-off).
    # A continuous adjoint is O(dt) off, about 10% at 10 steps, so the absolute bound at
    # each step count follows dt and an error above it fails. No peer-median check: the
    # reference is exact, so the bounds decide, and a median over exact discrete peers
    # would flag a valid O(dt) adjoint. Up to 1e3 steps only: the horizon sweep already
    # runs 1e4, and repeating it here cost 5 to 8 minutes per solver of the CI budget.
    status_check=[
        max_error(0.2, at=10),
        max_error(0.02, at=100),
        max_error(2e-3, at=1000),
    ],
)
problem.add_experiment(
    "gradient/horizon_sweep_limits",
    horizon_sweep_limits,
    plot_description=(
        "Per-solver rollout limits: the step count at first failure (out of memory, "
        "timeout), and wall time and peak memory per successful VJP, from 10 to "
        "$10^4$ steps to a fixed end time ($10^5$ beyond the CI budget, see the config)."
    ),
    ic={"name": "uniform", "seed": 0},
    runs=[
        {
            "name": "tape",
            "physics": {**_SLAB, "nx": 32, "steps": _HORIZON_STEPS},
        },
        {
            "name": "checkpoint",
            "physics": {
                **_SLAB,
                "nx": 32,
                "steps": _HORIZON_STEPS,
                "adjoint_checkpoints": "sqrt",
            },
        },
    ],
    plot=plot_horizon_sweep_limits,
)

# Cost
problem.add_experiment(
    "cost/temporal_cost",
    temporal_cost,
    plot_description="Forward wall-clock time against the number of steps.",
    physics={**_SLAB, "nx": 32, "steps": [10, 100, 1000, 10000]},
    cost={"n_trials": 3},
    plot=plot_cost,
)
problem.add_experiment(
    "cost/vjp_cost",
    vjp_cost,
    plot_description="VJP wall-clock time against mesh size and against the number of steps.",
    runs=[
        {
            "name": "by_N",
            "physics": {**_SLAB, "nx": [8, 16, 32, 64], "steps": 100},
            "cost": {"n_trials": 3},
        },
        {
            "name": "by_steps",
            # Three timed trials each, up to 1e3 steps: 1e4 steps would add about 8 to
            # 10 minutes on Firedrake.
            "physics": {**_SLAB, "nx": 32, "steps": [10, 100, 1000]},
            "cost": {"n_trials": 3},
        },
    ],
    plot=plot_cost,
)

# Optimization
problem.add_experiment(
    "optimization/conductivity_recovery_bfgs",
    conductivity_recovery,
    optimizer="bfgs",
    plot_description=(
        "Misfit to the temperature of the two-Gaussian density after 100 steps against "
        "L-BFGS iteration, starting from the uniform density."
    ),
    ic={"name": "uniform", "seed": 0},
    physics={
        **_SLAB,
        "nx": 16,
        "ny": 8,
        "steps": 100,
        "compliance_key": "identification_error",
        "penalty_weight": 0.0,
        "x_min": 1e-3,
        "snap_interval": 10,
        # The target is the exact discrete final temperature for the true density
        # (references.discrete_temperature): the misfit there is about 1e-13. From
        # the uniform start L-BFGS stops at a local minimum, 1.8e-4 of the initial
        # misfit, near iteration 180.
        "target_rho_from_two_gaussians": True,
    },
    optim={"max_iters": 300},
    plot=plot_conductivity_recovery,
)

_register_exclusions(problem)

__all__ = ["problem"]
