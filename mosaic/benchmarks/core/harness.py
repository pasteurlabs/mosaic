# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable timing harness for benchmark suites.

Centralises the warmup + repeated-trial pattern that appears in every
timing suite (cost, gradient, optimization) together with peak-VRAM/RAM
sampling and exception classification.

The harness is **solver- and problem-agnostic**: callers pass a thunk and
get back a :class:`TimedResult` describing what happened. All
problem-specific input construction and result post-processing stays in
the suite.

Typical use::

    result = run_timed_trials(
        lambda: t.apply(inputs),
        n_trials=3,
        wall_limit_s=1000.0,
        gpu_id=gpu_id,
        container_id=container_id,
    )
    if result.failure is not None:
        ...  # record failure, stop sweep
    record = result.as_record()  # {"mean", "std", "vram_peak_mib", ...}
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from mosaic.benchmarks.core.memory import MemoryPoller


def classify_failure(exc_name: str, exc_str: str) -> str:
    """Map an exception type+message to a short failure-type label.

    Returns one of: ``container_died``, ``OOM``, ``timeout``, ``nan``, ``error``.
    """
    s = exc_str.lower()
    # A Tesseract server that dies mid-request (OOM-killed, segfault, abort in
    # a native extension) drops the HTTP connection instead of returning an
    # error response. The client then raises ``requests.ConnectionError``
    # whose message depends on who closed the socket: the dying process, the
    # Docker port proxy, or nothing listening on the retry.
    if exc_name == "ContainerDied" or (
        "connection aborted" in s
        or "connection reset" in s
        or "remote end closed connection" in s
        or "connection refused" in s
    ):
        return "container_died"
    # Unambiguous out-of-memory markers across CUDA / XLA / Torch / cuBLAS /
    # cuDNN / the OS OOM-killer. Kept conservative (only memory-specific
    # phrases) so a genuine crash is never hidden as a resource ceiling — a
    # mislabelled OOM should surface as a louder `fail`, not a quieter frontier
    # move (see the frontier caveat in the reporting docs).
    if (
        "resource_exhausted" in s
        or "out of memory" in s
        or "out-of-memory" in s
        or "out of gpu memory" in s
        or "oom killer" in s
        or "oom-killer" in s
        or "cuda_error_out_of_memory" in s
        or "cudaerrormemoryallocation" in s
        or "cublas_status_alloc_failed" in s
        or "cudnn_status_alloc_failed" in s
        or "failed to allocate" in s
    ):
        return "OOM"
    if (
        exc_name
        in (
            "WatchdogTimeout",
            "WatchdogError",
            "TimeoutError",
            "ReadTimeout",
            "ConnectTimeout",
        )
        or "timeout" in exc_name.lower()
    ):
        return "timeout"
    if "nan" in s or "not finite" in s:
        return "nan"
    return "error"


@dataclass
class TimedResult:
    """Outcome of :func:`run_timed_trials`.

    Attributes:
        times: Per-trial elapsed seconds. Empty if the warmup raised before
            any trial ran.
        mem: ``{"vram_peak_mib", "ram_peak_mib", "cpu_busy_mean"}`` from
            :class:`MemoryPoller`.
        wall_limit_hit: ``True`` iff the first trial exceeded ``wall_limit_s``
            and the loop stopped early.
        first_elapsed: Elapsed seconds for the first trial, or ``None`` if no
            trial completed.
        last_value: Last return value of ``fn`` from inside the trial loop
            (warmup return value is discarded). Only populated when
            ``capture_value=True``; otherwise ``None``.
        failure: ``None`` on success; otherwise
            ``{"failure_type", "exc_type", "exc_msg", "traceback"}``.
        warmup_elapsed: Elapsed seconds for the warmup call, or ``None`` if
            it raised.
    """

    times: list[float]
    mem: dict
    wall_limit_hit: bool
    first_elapsed: float | None
    last_value: Any | None
    failure: dict | None
    warmup_elapsed: float | None = None

    @property
    def succeeded(self) -> bool:
        """True if the timed run produced no failure."""
        return self.failure is None

    def as_record(self, **extra: object) -> dict:
        """Return a dict suitable for inserting into a suite result.

        On success: ``{"mean", "std", "trials_s", "first_call_s", **mem, **extra}``.
        On failure: ``{"status": "failed", "trials_s", **failure, **mem, **extra}``,
        plus ``first_call_s`` if the warmup completed.

        ``trials_s`` is the raw list of per-trial elapsed seconds (in trial
        order). It's emitted unconditionally so downstream tooling can
        recompute distributional statistics (min, median, percentiles, …)
        without re-running the benchmark. On warmup-time failure the list
        is empty; on mid-trial failure it contains every successful trial
        before the exception.

        ``first_call_s`` is the warmup call's elapsed time. It includes the
        compilation and setup that the timed trials reuse, so it is reported
        next to ``mean`` but is not part of it.
        """
        trials = [float(t) for t in self.times]
        first_call = (
            {"first_call_s": float(self.warmup_elapsed)}
            if self.warmup_elapsed is not None
            else {}
        )
        if self.failure is not None:
            return {
                "status": "failed",
                "trials_s": trials,
                **first_call,
                **self.failure,
                **self.mem,
                **extra,
            }
        return {
            "mean": float(jnp.mean(jnp.array(self.times))),
            "std": float(jnp.std(jnp.array(self.times)))
            if len(self.times) > 1
            else 0.0,
            "trials_s": trials,
            **first_call,
            **self.mem,
            **extra,
        }


def run_timed_trials(
    fn: Callable[[], Any],
    *,
    n_trials: int,
    wall_limit_s: float,
    gpu_id: int | str | None = None,
    container_id: str | None = None,
    capture_value: bool = False,
    setup: Callable[[], Any] | None = None,
) -> TimedResult:
    """Run ``fn`` n_trials times under a :class:`MemoryPoller`.

    Behaviour:
      * ``setup()``, when given, runs once before the warmup. It is neither
        timed nor returned, but a failure in it is recorded like one in ``fn``.
      * One warmup ``fn()`` call is performed first to absorb per-solver JIT
        compilation, first-touch CUDA kernel caching, and scan-unroll tracing.
        Its elapsed time is kept as ``warmup_elapsed`` and is not one of the
        trials.
      * ``n_trials`` timed calls follow, each bracketed by ``perf_counter``.
      * If the first timed trial exceeds ``wall_limit_s``, the loop stops
        immediately and ``wall_limit_hit`` is set on the result.
      * If ``fn`` raises (during warmup or any trial), ``failure`` is
        populated via :func:`classify_failure` and timing stops where it
        was. The sampler context unwinds normally so peak memory is still
        reported.
      * ``capture_value=True`` stores the last successful ``fn()`` return
        value from inside the trial loop (useful for grabbing a gradient
        for ``grad_norm`` / snapshotting).
      * The poller covers setup, warmup and trials. ``vram_peak_mib`` is the
        peak used memory of device ``gpu_id`` and ``ram_peak_mib`` the peak
        memory of container ``container_id``; either is ``None`` when its
        argument is. ``cpu_busy_mean`` is the container's mean CPU use over
        the same window, in cores, and ``None`` without a container. See
        :mod:`mosaic.benchmarks.core.memory` for what the numbers include.
    """
    sampler = MemoryPoller(gpu_id, container_id)
    times: list[float] = []
    last_value: Any = None
    wall_limit_hit = False
    first_elapsed: float | None = None
    warmup_elapsed: float | None = None
    failure: dict | None = None
    try:
        with sampler:
            if setup is not None:
                setup()
            t0 = time.perf_counter()
            fn()  # warmup; return value intentionally discarded
            warmup_elapsed = time.perf_counter() - t0
            for i in range(n_trials):
                t0 = time.perf_counter()
                v = fn()
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                if i == 0:
                    first_elapsed = elapsed
                if capture_value:
                    last_value = v
                if i == 0 and elapsed > wall_limit_s:
                    wall_limit_hit = True
                    break
    except Exception as exc:
        failure = {
            "failure_type": classify_failure(type(exc).__name__, str(exc)),
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc),
            "traceback": traceback.format_exc(),
        }
    mem = sampler.summary
    return TimedResult(
        times=times,
        mem=mem,
        wall_limit_hit=wall_limit_hit,
        first_elapsed=first_elapsed,
        last_value=last_value,
        failure=failure,
        warmup_elapsed=warmup_elapsed,
    )
