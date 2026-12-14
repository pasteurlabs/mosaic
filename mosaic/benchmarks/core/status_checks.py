# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit, extensible status checks for per-experiment classification.

A status check is a callable ``(summary) -> tuple[str, str] | None`` where
``summary`` is a per-suite dataclass carrying the metrics the check needs.
The return is either ``None`` (check doesn't fire / doesn't apply) or
``(status, reason)`` with ``status == "anomaly"``. The classifier walks
the check list in order; the first ``anomaly`` wins.

Built-in checks for each suite are factory functions that capture their
threshold and return a callable matching the suite's summary type.
User-defined checks can be plain functions with the same signature — the
classifier doesn't care whether a check came from a factory or was
hand-written, only that its signature accepts the summary. Add a new check
by writing it next to the ``.add_experiment(status_check=[...])`` call —
no core-code edits needed. A check that bounds one of the status diff's
metrics can say so with :func:`with_limit`, and the diff then shows that
bound next to the metric's change.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .utils import convergence_order

# A check returns (status, reason) on anomaly, or None on pass / not-applicable.
CheckOutcome = tuple[str, str] | None


# ── Per-suite summary dataclasses ────────────────────────────────────────────
# Each suite's classifier builds one of these per solver, then walks the
# experiment's check list passing the summary in. The fields below are the
# stable contract that user-defined checks can rely on.


@dataclass
class ForwardSummary:
    """Per-solver summary handed to forward-suite checks.

    ``errs_by_pval`` and ``peer_medians_by_pval`` are aligned: the keys are
    sweep-parameter values (e.g. ``"N"`` values, ``"nu"`` values). Entries
    only appear for sweep points where the solver produced a valid result.

    ``n_valid_points`` counts the points that can actually be judged, i.e.
    those carrying a positive peer median. A point only this solver reached
    has nothing to compare against, so counting it would raise the bar for a
    majority that no amount of bad results could clear.

    ``metrics_by_pval`` holds the full metrics dict of each valid point, for
    checks on quantities other than ``error``.
    """

    errs_by_pval: dict[Any, float] = field(default_factory=dict)
    peer_medians_by_pval: dict[Any, float] = field(default_factory=dict)
    n_valid_points: int = 0
    metrics_by_pval: dict[Any, dict] = field(default_factory=dict)


@dataclass
class CostSummary:
    """Per-solver summary handed to cost-suite checks."""

    solver_median_time: float | None = None
    peer_median_time: float | None = None


@dataclass
class FdCheckSummary:
    """Per-solver summary handed to gradient/fd_check checks.

    ``best_cosine``: max cosine across ε values for this solver.
    ``best_rel_err``: min (across ε) of the median-across-FD-directions rel error.
    ``peer_rel_err_median``: peer median of ``best_rel_err`` across solvers; ``None``
    when fewer than 3 peers reported a valid value.
    """

    best_cosine: float | None = None
    best_rel_err: float | None = None
    peer_rel_err_median: float | None = None


@dataclass
class OptimizationSummary:
    """Per-solver summary handed to optimization-suite checks.

    ``final_initial_ratio``: ``loss_final / |loss_initial|`` for the
    worst-case (highest-|initial-loss|) trajectory. A solver that didn't
    reduce loss has ratio ≥ 1.

    ``final_value``: ``loss_final`` of that trajectory.

    ``peer_final_median``: the median of ``final_value`` across solvers, or
    ``None`` when fewer than 3 solvers reported one.
    """

    final_initial_ratio: float | None = None
    final_value: float | None = None
    peer_final_median: float | None = None


# ── Built-in check factories ─────────────────────────────────────────────────


def with_limit(
    check: Callable, quantity: str, bound: Callable[[Any], float | None]
) -> Callable:
    """Record on *check* the value of *quantity* past which it fires.

    ``check.limit`` is ``(quantity, bound)``, where ``bound(summary)`` returns
    that value for one solver's summary, or ``None`` when the check can't
    state one.
    """
    check.limit = (quantity, bound)
    return check


def median_k(k: float, floor: float = 0.0) -> Callable[[ForwardSummary], CheckOutcome]:
    """Anomaly if the solver's error exceeds ``k × peer-median`` on at least half of valid sweep points.

    ``floor`` is a lower bound on the peer median. Set it where the peers
    agree to within round-off, e.g. when solvers return a float32 scalar.
    A peer median at that level is noise, and a peer-relative ratio would
    flag solvers that differ from it by a few ulp.
    """

    def _check(s: ForwardSummary) -> CheckOutcome:
        bad: list[tuple[Any, float, float]] = []
        for pval, err in s.errs_by_pval.items():
            med = s.peer_medians_by_pval.get(pval, 0.0)
            if med > 0 and err > k * max(med, floor):
                bad.append((pval, err, med))
        # Half rounded up: with an odd number of points, // 2 would fire on a
        # minority of them, and a three-point sweep on a single one.
        if not bad or len(bad) < max(1, (s.n_valid_points + 1) // 2):
            return None
        worst = max(bad, key=lambda t: t[1] / max(t[2], 1e-300))
        ratio = worst[1] / max(worst[2], 1e-300)
        return (
            "anomaly",
            (
                f"error {worst[1]:.3g} at sweep={worst[0]} is {ratio:.1f}× peer median "
                f"({worst[2]:.3g}); threshold k={k}"
                + (f", floor={floor:g}" if floor else "")
            ),
        )

    return _check


def max_error(
    threshold: float, *, at: Any = None
) -> Callable[[ForwardSummary], CheckOutcome]:
    """Anomaly if any sweep point's error exceeds ``threshold`` (absolute).

    ``at`` judges that one sweep value only, for sweeps whose other points
    show convergence rather than meet the bound.
    """

    def _check(s: ForwardSummary) -> CheckOutcome:
        bad = [
            (p, e)
            for p, e in s.errs_by_pval.items()
            if e > threshold and (at is None or str(p) == str(at))
        ]
        if not bad:
            return None
        worst = max(bad, key=lambda t: t[1])
        return (
            "anomaly",
            f"error {worst[1]:.3g} at sweep={worst[0]} > max_error={threshold}",
        )

    # With ``at``, the bound covers one sweep point, while the status diff
    # compares the error across the whole sweep.
    return with_limit(_check, "error", lambda _s: threshold if at is None else None)


def min_order(order: float) -> Callable[[ForwardSummary], CheckOutcome]:
    """Anomaly if the observed order of accuracy in ``N`` is below ``order``.

    For forward experiments that sweep ``N``; see :func:`convergence_order`.
    Passes when the order can't be measured.
    """

    def _check(s: ForwardSummary) -> CheckOutcome:
        measured = convergence_order(s.errs_by_pval)
        if measured is None or measured >= order:
            return None
        return (
            "anomaly",
            f"error converges at order {measured:.2f} in N, below min_order={order}",
        )

    return _check


def max_peer_k(k: float) -> Callable[[CostSummary], CheckOutcome]:
    """Cost suite: anomaly if median wall-clock time > ``k × peer median``.

    The peers are the solvers on the same device class (GPU or CPU).
    """

    def _check(s: CostSummary) -> CheckOutcome:
        if s.solver_median_time is None or s.peer_median_time is None:
            return None
        if s.solver_median_time <= k * s.peer_median_time:
            return None
        ratio = s.solver_median_time / s.peer_median_time
        return (
            "anomaly",
            (
                f"median time {s.solver_median_time:.1f}s is {ratio:.0f}× peer median "
                f"({s.peer_median_time:.2f}s); threshold k={k}"
            ),
        )

    return _check


def min_cosine(threshold: float) -> Callable[[FdCheckSummary], CheckOutcome]:
    """Gradient fd_check: anomaly if best-ε FD cosine < ``threshold``."""

    def _check(s: FdCheckSummary) -> CheckOutcome:
        if s.best_cosine is None or s.best_cosine >= threshold:
            return None
        return ("anomaly", f"best FD cosine {s.best_cosine:.4f} < {threshold}")

    return with_limit(_check, "cosine", lambda _s: threshold)


def max_rel_err(threshold: float) -> Callable[[FdCheckSummary], CheckOutcome]:
    """Gradient fd_check: anomaly if best-ε median rel_error > ``threshold``."""

    def _check(s: FdCheckSummary) -> CheckOutcome:
        if s.best_rel_err is None or s.best_rel_err <= threshold:
            return None
        return (
            "anomaly",
            f"best-ε median FD rel_err {s.best_rel_err:.2e} > max_rel_err={threshold:.0e}",
        )

    return with_limit(_check, "rel_err", lambda _s: threshold)


def rel_err_peer_outlier(k: float) -> Callable[[FdCheckSummary], CheckOutcome]:
    """Gradient fd_check: anomaly if best-ε rel_err > ``k × peer median`` (requires ≥3 valid peers)."""

    def _check(s: FdCheckSummary) -> CheckOutcome:
        if s.best_rel_err is None or s.peer_rel_err_median is None:
            return None
        if s.peer_rel_err_median <= 0:
            return None
        if s.best_rel_err <= k * s.peer_rel_err_median:
            return None
        ratio = s.best_rel_err / s.peer_rel_err_median
        return (
            "anomaly",
            (
                f"best-ε rel_err {s.best_rel_err:.2e} is {ratio:.1f}× peer median "
                f"({s.peer_rel_err_median:.2e}); threshold k={k}"
            ),
        )

    def _bound(s: FdCheckSummary) -> float | None:
        if s.peer_rel_err_median is None or s.peer_rel_err_median <= 0:
            return None
        return k * s.peer_rel_err_median

    return with_limit(_check, "rel_err", _bound)


def max_final_ratio(threshold: float) -> Callable[[OptimizationSummary], CheckOutcome]:
    """Optimization suite: anomaly if final/initial loss ratio > ``threshold``.

    Fires when the optimiser didn't reduce loss sufficiently.
    """

    def _check(s: OptimizationSummary) -> CheckOutcome:
        if s.final_initial_ratio is None or s.final_initial_ratio <= threshold:
            return None
        return (
            "anomaly",
            f"final/initial = {s.final_initial_ratio:.2f} (> {threshold})",
        )

    return with_limit(_check, "final_ratio", lambda _s: threshold)


def max_final_peer_dev(
    threshold: float,
) -> Callable[[OptimizationSummary], CheckOutcome]:
    """Optimization suite: anomaly if the final value is more than ``threshold`` from the peer median.

    The deviation is relative and counts on either side, since a solver that
    ends far below its peers is as suspect as one that ends far above them.
    Needs at least 3 solvers.
    """

    def _check(s: OptimizationSummary) -> CheckOutcome:
        if s.final_value is None or not s.peer_final_median:
            return None
        dev = abs(s.final_value - s.peer_final_median) / abs(s.peer_final_median)
        if dev <= threshold:
            return None
        return (
            "anomaly",
            (
                f"final value {s.final_value:.4g} is {100 * dev:.0f}% from the "
                f"peer median {s.peer_final_median:.4g} (> {threshold})"
            ),
        )

    return _check


def normalize(checks: list[Callable] | Callable | None) -> list[Callable]:
    """Coerce ``None`` / single callable to the canonical list-of-callables form."""
    if not checks:
        return []
    if callable(checks):
        return [checks]
    if isinstance(checks, list):
        return list(checks)
    raise TypeError(
        f"status_check must be a list of callables; got {type(checks).__name__}"
    )
