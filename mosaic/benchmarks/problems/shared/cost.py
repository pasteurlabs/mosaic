# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost suite: forward and VJP wall-clock timing sweeps.

Three kernels:
  * :func:`spatial_cost`  — forward pass timing vs N (fixed step count)
  * :func:`temporal_cost` — forward pass timing vs step count (fixed N)
  * :func:`vjp_cost`      — VJP request timing, registered twice in
                            each problem config (``by_N`` / ``by_steps``
                            variants) since the framework supports one
                            sweep axis at a time and the on-disk schema
                            (one ``{by_N, by_steps}`` result) becomes two
                            single-axis sub-experiment outputs.

Timing semantics (apply to every experiment in this module):
  * ``mean`` / ``std`` are in seconds, aggregated across ``cost.n_trials``
    repeated calls. Default ``n_trials = 3``. Plot code multiplies by 1000
    for a millisecond presentation.
  * ``trials_s`` carries the raw per-trial elapsed times so distributional
    statistics can be recomputed without rerunning.
  * Each (solver, sweep-point) pair does one warmup call before the trial
    loop — absorbs per-solver JIT compilation, first-touch CUDA kernel
    caching, and scan-unroll tracing. Its time is recorded as
    ``first_call_s`` and is not part of ``mean``. Sweep points share a
    container, so work a solver does once for all sizes lands in the first
    point's ``first_call_s`` only.
  * Each entry also records ``vram_peak_mib`` and ``ram_peak_mib``, the
    peaks over warmup and trials of the device's NVML used memory (CUDA
    context and allocator pools included) and of the solver container's
    memory. Allocator pools survive from one sweep point to the next, so a
    point's peak is at least what the smaller points before it left
    resident. ``cpu_busy_mean`` is the container's CPU time over the same
    window divided by its wall time, the number of cores kept busy on
    average. See :mod:`mosaic.benchmarks.core.memory`.
  * A per-trial wall-clock limit of ``_SPATIAL_WALL_S`` seconds is enforced.
    If the first trial exceeds this limit, the kernel sets ``stop_sweep``
    on its return so the framework marks remaining values as None and
    moves on to the next solver.
  * Solvers that raise an exception at a given value behave the same way —
    the failure-shape record is stored at that value, remaining values
    become None.
  * ``vjp_cost`` additionally stores one gradient field snapshot per
    (solver, sweep-value) under ``gradient_fields.npz``.

Run from the terminal:
    mosaic run <problem> cost [--experiments EXPR] [--plots-only]
"""

from __future__ import annotations

import os
from typing import Any

import jax.numpy as jnp
import numpy as np

from mosaic.benchmarks.core.experiment import (
    KernelContext,
    _build_result_envelope,
    _flatten_by_solver,
    kernel,
)
from mosaic.benchmarks.core.hardware import get_hardware_info
from mosaic.benchmarks.core.harness import run_timed_trials
from mosaic.benchmarks.core.io import save_field_snapshots_npz
from mosaic.benchmarks.core.memory import container_id_from_tesseract
from mosaic.benchmarks.core.runner import current_worker_context
from mosaic.benchmarks.core.utils import active_differentiable_solvers, active_solvers

_SPATIAL_WALL_S = 1000


def _timed_kernel(
    t: Any,
    ctx: KernelContext,
    *,
    timed_call: Any,
    capture_value: bool = False,
    setup: Any = None,
) -> dict:
    """Shared body for every cost kernel — run ``timed_call`` under :func:`run_timed_trials`.

    Return the standard ``mean/std/...`` record, optionally capture the last
    call's value as a snapshot, and signal ``stop_sweep`` on wall-limit-hit /
    failure so the framework marks remaining sweep values as None for this solver.
    """
    cost_cfg = ctx.run.get("cost", {})
    n_trials = cost_cfg.get("n_trials", 3)
    result = run_timed_trials(
        timed_call,
        n_trials=n_trials,
        wall_limit_s=_SPATIAL_WALL_S,
        gpu_id=current_worker_context().gpu_id,
        container_id=container_id_from_tesseract(t),
        capture_value=capture_value,
        setup=setup,
    )

    record = result.as_record()
    snapshot: np.ndarray | None = None
    if capture_value and result.last_value is not None:
        grad_norm = float(jnp.linalg.norm(result.last_value))
        record = result.as_record(grad_norm=grad_norm)
        snapshot = np.array(result.last_value)

    # Tell the framework *why* the sweep should (or shouldn't) stop here.
    # Two axes matter — whether to continue, and whether it's a real bug:
    #
    #   wall_limit  — this point was already too slow; every larger point is
    #                 slower still. Monotone in size → stop. Not a bug.
    #   resource    — OOM / timeout. Monotone in size (a bigger problem won't
    #                 fit if this one didn't) → stop. Platform-dependent
    #                 resource ceiling, NOT a solver bug: expected at large
    #                 sizes and can't be encoded as an explicit exclusion.
    #   error       — compile error, NaN, container death. Point-specific: a
    #                 larger sweep value may well succeed (e.g. a power-of-two
    #                 grid after a non-power-of-two crashed) → CONTINUE, and
    #                 this IS a bug the report must surface.
    #
    # ``stop_sweep`` (legacy boolean) stays True for the two monotone stops.
    if result.wall_limit_hit:
        stop_reason = "wall_limit"
    elif result.failure is not None:
        ftype = result.failure.get("failure_type")
        stop_reason = "resource" if ftype in ("OOM", "timeout") else "error"
    else:
        stop_reason = None
    return {
        "metrics": record,
        "snapshot": snapshot,
        "stop_sweep": stop_reason in ("wall_limit", "resource"),
        "stop_reason": stop_reason,
    }


# ── Aggregates ───────────────────────────────────────────────────────────────


_CI_ISOLATION_NOTE = (
    "Wall-clock times measured on a dedicated per-suite VM{cores} in CI."
    " Absolute times may vary ±10-15% across runs, and rankings can"
    " differ on other GPUs, most for solvers that compute in float64."
)


def _cost_extras(tags: dict[str, str] | None) -> dict:
    """The hardware record and, in CI, the isolation note."""
    hardware = get_hardware_info(tags)
    extras: dict = {"hardware": hardware}
    if os.environ.get("CI"):
        cores = hardware.get("cpu_physical_cores")
        extras["_isolation_note"] = _CI_ISOLATION_NOTE.format(
            cores=f" with {cores} CPU cores" if cores else ""
        )
    return extras


def _cost_aggregate(
    by_solver: Any, *, cfg: Any, run: Any, sweep_values: Any, sweep_key: Any, **_kw: Any
) -> dict:
    """Build unified result envelope for cost experiments."""
    flat_results = _flatten_by_solver(by_solver, sweep_key)
    extras = _cost_extras(_kw.get("tags"))
    return _build_result_envelope(
        cfg=cfg,
        suite="cost",
        exp_key=_kw.get("exp_key", "cost"),
        run=run,
        sweep_key=sweep_key,
        sweep_values=sweep_values,
        results=flat_results,
        extras=extras,
    )


def _vjp_cost_aggregate(
    by_solver: Any,
    *,
    cfg: Any,
    run: Any,
    sweep_values: Any,
    sweep_key: Any,
    out_dir: Any,
    snapshots: Any,
    snapshot_filename: Any,
    snapshot_prefixes: Any,
    **_kw: Any,
) -> dict:
    """Like :func:`_cost_aggregate` plus a gradient-field NPZ save."""
    # Save gradient snapshots from successful trials.
    if snapshots:
        shared_key = "N_values" if sweep_key != "steps" else "steps_values"
        save_field_snapshots_npz(
            out_dir,
            solver_names=list(snapshots.keys()),
            per_solver_arrays=snapshots,
            shared_arrays={shared_key: np.array(sweep_values)},
            filename=snapshot_filename,
            prefixes=snapshot_prefixes,
        )

    flat_results = _flatten_by_solver(by_solver, sweep_key)
    extras = _cost_extras(_kw.get("tags"))
    return _build_result_envelope(
        cfg=cfg,
        suite="cost",
        exp_key=_kw.get("exp_key", "vjp_cost"),
        run=run,
        sweep_key=sweep_key,
        sweep_values=sweep_values,
        results=flat_results,
        extras=extras,
    )


# ── Kernels ──────────────────────────────────────────────────────────────────


@kernel(
    sweep_mode="default",
    selector_fn=active_solvers,
    ic_sweep=True,
    catch=False,  # cost owns its own failure handling via stop_sweep
    aggregate_fn=_cost_aggregate,
)
def spatial_cost(t: Any, ctx: KernelContext) -> dict:
    """Forward-pass wall-clock timing at one (solver, N) point.

    Returns ``{"metrics": {mean, std, trials_s, first_call_s, vram_peak_mib,
    ram_peak_mib}, "stop_sweep": bool}``; on failure / wall-limit-hit, the
    metrics dict carries the failure shape and ``stop_sweep=True``.
    """
    inputs = ctx.make_inputs(ctx.name, ctx.ic, **ctx.phys)
    return _timed_kernel(t, ctx, timed_call=lambda: t.apply(inputs))


@kernel(
    sweep_mode="default",
    selector_fn=active_solvers,
    ic_sweep=False,
    catch=False,
    aggregate_fn=_cost_aggregate,
)
def temporal_cost(t: Any, ctx: KernelContext) -> dict:
    """Forward-pass wall-clock timing at one (solver, steps) point.

    ``ic_sweep=False``: IC shape is independent of ``steps``, so the
    framework builds the IC once at the run's base physics (with the
    fixed N) and reuses it across every step value.
    """
    inputs = ctx.make_inputs(ctx.name, ctx.ic, **ctx.phys)
    return _timed_kernel(t, ctx, timed_call=lambda: t.apply(inputs))


@kernel(
    sweep_mode="default",
    selector_fn=active_differentiable_solvers,
    ic_sweep=True,
    catch=False,
    aggregate_fn=_vjp_cost_aggregate,
    snapshot_filename="gradient_fields.npz",
    snapshot_prefixes=("grad",),
)
def vjp_cost(t: Any, ctx: KernelContext) -> dict:
    """VJP wall-clock timing + gradient snapshot at one (solver, sweep-value) point.

    Registered twice in each problem config — once as a ``by_N`` variant
    sweeping ``N`` at fixed ``steps``, once as a ``by_steps`` variant
    sweeping ``steps`` at fixed ``N``. Each variant produces its own
    ``result.json`` under ``cost/vjp_cost/<variant_name>/`` and shares
    the same kernel + aggregate; the aggregate keys output by sweep_key.

    Times only the ``vector_jacobian_product`` request, which recomputes the
    forward solution in every solver, so one gradient from scratch. The
    cotangent of ``sum(output**2)`` comes from one untimed ``apply``.
    """
    inputs = ctx.make_inputs(ctx.name, ctx.ic, **ctx.phys)
    cotangent: dict[str, np.ndarray] = {}

    def set_cotangent() -> None:
        out = t.apply(inputs)[ctx.output_key]
        cotangent[ctx.output_key] = 2.0 * np.asarray(out)

    def vjp() -> Any:
        return t.vector_jacobian_product(
            inputs,
            vjp_inputs=[ctx.ic_key],
            vjp_outputs=[ctx.output_key],
            cotangent_vector=cotangent,
        )[ctx.ic_key]

    return _timed_kernel(
        t, ctx, timed_call=vjp, setup=set_cotangent, capture_value=True
    )
