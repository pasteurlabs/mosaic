# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the PR status diff tells a reviewer beyond status transitions.

Covers the cost and memory comparison per sweep point, base results that are
missing or stale, runs on different hardware, check limits next to a metric's
change, and links from the diff to the charts in the docs.
"""

from __future__ import annotations

import pytest

from mosaic.benchmarks.core.status import (
    NOT_RUN,
    OK,
    Cell,
    diff_snapshots,
    render_diff_markdown,
)


def _cell(status: str = OK, **extra) -> dict:
    return {
        "status": status,
        "reason": "",
        "category": "",
        "stale": extra.pop("stale", False),
        "resource_frontier": "",
        "metrics": extra.pop("metrics", {}),
        "limits": extra.pop("limits", {}),
        "points": extra.pop("points", {}),
        "hardware": extra.pop("hardware", {}),
        **extra,
    }


def _snap(cells: dict[str, dict], label: str = "cost/spatial_cost") -> dict:
    """One ns-grid row holding *cells* (solver -> cell dict)."""
    suite, _, experiment = label.partition("/")
    return {
        "score": 0.9,
        "problems": {
            "ns-grid": {
                "problem": "ns-grid",
                "solvers": sorted(cells),
                "rows": [
                    {
                        "suite": suite,
                        "experiment": experiment,
                        "label": label,
                        "sweep_key": "N",
                        "cells": cells,
                    }
                ],
            }
        },
    }


def _times(**by_n: float) -> dict:
    return {n.lstrip("n"): {"time_s": t} for n, t in by_n.items()}


# ── cost and memory per sweep point ─────────────────────────────────────────


def test_a_change_at_one_end_of_a_sweep_is_reported_with_every_point():
    """The median of a sweep hides a change at its large end (#306)."""
    old = _snap({"OpenFOAM": _cell(points=_times(n64=1.07, n128=3.5, n256=37.4))})
    new = _snap({"OpenFOAM": _cell(points=_times(n64=1.10, n128=3.4, n256=16.4))})
    (shift,) = diff_snapshots(old, new)["point_shifts"]
    assert shift["direction"] == "improvement"
    assert [p["value"] for p in shift["points"]] == ["64", "128", "256"]
    assert [p["flagged"] for p in shift["points"]] == [[], [], ["time_s"]]
    assert shift["points"][2]["ratio"]["time_s"] == pytest.approx(16.4 / 37.4)


def test_opposite_moves_across_a_sweep_are_mixed():
    """Small grids slower and large grids faster both show up (#307)."""
    old = _snap({"INS.jl": _cell(points=_times(n64=0.085, n256=9.0))})
    new = _snap({"INS.jl": _cell(points=_times(n64=0.16, n256=2.0))})
    (shift,) = diff_snapshots(old, new)["point_shifts"]
    assert shift["direction"] == "mixed"
    md = render_diff_markdown(diff_snapshots(old, new))
    assert "time slower at N = 64 (1.88×); time faster at N = 256 (0.22×)" in md


def test_moves_within_the_threshold_are_quiet():
    old = _snap({"s": _cell(points=_times(n64=1.0, n128=2.0))})
    new = _snap({"s": _cell(points=_times(n64=1.2, n128=1.7))})
    assert diff_snapshots(old, new)["point_shifts"] == []


def test_memory_peaks_are_compared_per_point():
    """A VRAM cut shows up even when the time doesn't move (#329)."""
    old_pts = {"48": {"time_s": 10.0, "vram_peak_mib": 67.0 * 1024}}
    new_pts = {"48": {"time_s": 10.5, "vram_peak_mib": 5.6 * 1024}}
    d = diff_snapshots(
        _snap({"XLB": _cell(points=old_pts)}), _snap({"XLB": _cell(points=new_pts)})
    )
    (shift,) = d["point_shifts"]
    assert shift["points"][0]["flagged"] == ["vram_peak_mib"]
    md = render_diff_markdown(d)
    assert "peak VRAM lower at N = 48 (0.08×)" in md
    assert "| 48 | 10 s → 10.5 s (1.05×) | 67.0 GiB → 5.6 GiB (**0.08×**) |" in md


def test_small_absolute_memory_moves_are_quiet():
    """+60% on a 50 MiB baseline is allocator noise, not a change."""
    old = _snap({"s": _cell(points={"64": {"time_s": 1.0, "ram_peak_mib": 50.0}})})
    new = _snap({"s": _cell(points={"64": {"time_s": 1.0, "ram_peak_mib": 80.0}})})
    assert diff_snapshots(old, new)["point_shifts"] == []


def test_points_on_one_side_only_are_listed_without_a_ratio():
    old = _snap({"s": _cell(points=_times(n64=1.0))})
    new = _snap({"s": _cell(points=_times(n64=2.0, n128=4.0))})
    (shift,) = diff_snapshots(old, new)["point_shifts"]
    assert shift["points"][1] == {
        "value": "128",
        "base": {},
        "pr": {"time_s": 4.0},
        "ratio": {},
        "flagged": [],
    }
    assert "| 128 | — → 4 s |" in render_diff_markdown(diff_snapshots(old, new))


def test_a_base_snapshot_without_points_is_named_not_compared():
    """A base written before snapshots carried points degrades to a note."""
    old = _snap({"s": _cell(metrics={"cost_time_s": 1.0})})
    new = _snap({"s": _cell(points=_times(n64=9.0))})
    d = diff_snapshots(old, new)
    assert d["point_shifts"] == []
    assert len(d["base_without_points"]) == 1
    md = render_diff_markdown(d)
    assert "_No status changes._" in md
    assert "1 cost cell(s) were not compared per sweep point" in md


def test_per_point_table_is_collapsed_under_its_summary_line():
    old = _snap({"s": _cell(points=_times(n64=1.0))})
    new = _snap({"s": _cell(points=_times(n64=2.0))})
    md = render_diff_markdown(diff_snapshots(old, new))
    assert "1 cost or memory change(s)" in md
    block = md[md.index("- 🔴 `ns-grid`") :]
    lines = block.splitlines()
    assert lines[1] == "<details><summary>Every sweep point</summary>"
    assert lines[3] == "| N | time, base → PR |"
    assert lines[5] == "| 64 | 1 s → 2 s (**2.00×**) |"
    assert lines[7] == "</details>"


# ── missing and stale base results ──────────────────────────────────────────


def test_cells_without_a_base_result_are_not_improvements():
    """·→✅ is what this run measured, not an improvement (#328)."""
    old = _snap({"a": _cell(NOT_RUN), "b": _cell(NOT_RUN)})
    new = _snap({"a": _cell(OK), "b": _cell("failed", reason="boom")})
    d = diff_snapshots(old, new)
    assert d["improvements"] == [] and d["regressions"] == []
    assert [r["solver"] for r in d["base_missing"]] == ["a", "b"]
    md = render_diff_markdown(d)
    assert "**0 improvement(s)**" in md
    assert "2 cell(s) with no base result (1 failed)" in md
    section = md[md.index("### No base result") :]
    # The failure comes first.
    assert section.index("**b**") < section.index("**a**")


def test_changes_against_a_stale_base_are_set_apart():
    """A base result that predates the solver's source can't judge it (#308)."""
    old = _snap(
        {
            "PhiFlow": _cell(stale=True, metrics={"fwd_error": 1.0}),
            "Exponax": _cell(stale=True),
        },
        label="forward/agreement/multimode",
    )
    new = _snap(
        {
            "PhiFlow": _cell(metrics={"fwd_error": 7.6}),
            "Exponax": _cell("failed", reason="boom"),
        },
        label="forward/agreement/multimode",
    )
    d = diff_snapshots(old, new)
    assert d["regressions"] == []
    assert [r["solver"] for r in d["stale_base"]] == ["Exponax"]
    assert d["metric_shifts"][0]["base_stale"] is True
    md = render_diff_markdown(d)
    assert "**0 regression(s)**" in md
    assert "metric change(s)" not in md
    assert "2 change(s) against stale base results" in md
    stale = md[md.index("### Changes against stale base results") :]
    assert "#### Status changes" in stale
    assert "#### 📊 Metric changes" in stale
    assert "**PhiFlow** · forward error 1 → 7.6 (+660%)" in stale


def test_stale_base_points_and_frontiers_are_set_apart_too():
    old = _snap({"s": _cell(stale=True, points=_times(n64=1.0))})
    new = _snap({"s": _cell(points=_times(n64=3.0), resource_frontier="128")})
    md = render_diff_markdown(diff_snapshots(old, new))
    stale = md[md.index("### Changes against stale base results") :]
    assert "#### ⏱ Cost and memory per sweep point" in stale
    assert "#### Resource-frontier shifts" in stale
    assert "cost or memory change(s)" not in md


# ── hardware ────────────────────────────────────────────────────────────────


def test_runs_on_different_hardware_are_named():
    """Base and PR on different CPU models (#314)."""
    base_hw = {"cpu": "AMD EPYC 7763 64-Core Processor (8 cores)"}
    pr_hw = {"cpu": "AMD EPYC 9V74 80-Core Processor (8 cores)"}
    old = _snap({"OpenFOAM": _cell(hardware=base_hw, points=_times(n64=1.0))})
    new = _snap({"OpenFOAM": _cell(hardware=pr_hw, points=_times(n64=1.6))})
    d = diff_snapshots(old, new)
    assert len(d["hardware_changes"]) == 1
    assert d["point_shifts"][0]["hardware_changed"] is True
    md = render_diff_markdown(d)
    assert "1 cell(s) on different hardware than base" in md
    assert "; ran on different hardware than base" in md
    assert (
        "- **OpenFOAM**: CPU AMD EPYC 7763 64-Core Processor (8 cores) → "
        "AMD EPYC 9V74 80-Core Processor (8 cores), in `ns-grid` "
        "(`cost/spatial_cost`)" in md
    )


def test_same_hardware_is_quiet():
    hw = {"gpu": "Tesla T4, 16384 MiB", "cpu": "AMD EPYC 7V12 (4 cores)"}
    d = diff_snapshots(
        _snap({"s": _cell(hardware=hw)}), _snap({"s": _cell(hardware=hw)})
    )
    assert d["hardware_changes"] == []


def test_hardware_is_collected_per_solver():
    from mosaic.benchmarks.core.status import _collect_hardware

    data = {
        "schema_version": 1,
        "results": [{"solver": "cpu", "sweep_value": "8", "metrics": {"mean": 1.0}}],
        "extras": {
            "hardware_by_solver": {
                "gpu": {
                    "gpus": ["Tesla T4, 16384 MiB"],
                    "cpu": "AMD EPYC 7V12 64-Core Processor",
                    "cpu_physical_cores": 4,
                },
                "cpu": {"cpu": "AMD EPYC 7763 64-Core Processor"},
            }
        },
    }
    cells = {"gpu": Cell(OK), "cpu": Cell(OK), "absent": Cell(NOT_RUN)}
    _collect_hardware(data, cells)
    assert cells["gpu"].hardware == {
        "gpu": "Tesla T4, 16384 MiB",
        "cpu": "AMD EPYC 7V12 64-Core Processor (4 cores)",
    }
    assert cells["cpu"].hardware == {"cpu": "AMD EPYC 7763 64-Core Processor"}
    assert cells["absent"].hardware == {}


# ── check limits ────────────────────────────────────────────────────────────


def _fd_view(rel_errs: dict[str, float]) -> dict:
    return {
        "by_solver": {
            s: {"eps_sweep": {"0.01": {"rel_error": [r], "cosine": 0.999}}}
            for s, r in rel_errs.items()
        }
    }


def test_fd_check_limits_take_the_tightest_bound():
    from mosaic.benchmarks.core.status import _refine_fd_check
    from mosaic.benchmarks.core.status_checks import (
        max_rel_err,
        min_cosine,
        rel_err_peer_outlier,
    )

    cells = {s: Cell(OK) for s in ("a", "b", "c")}
    checks = [min_cosine(0.99), max_rel_err(1e-2), rel_err_peer_outlier(10)]
    _refine_fd_check(_fd_view({"a": 1e-5, "b": 2e-5, "c": 3e-5}), cells, checks)
    # 10 × the peer median 2e-5 is tighter than the absolute 1e-2.
    assert cells["a"].limits == {"cosine": 0.99, "rel_err": pytest.approx(2e-4)}


def test_peer_limit_needs_peers():
    from mosaic.benchmarks.core.status import _refine_fd_check
    from mosaic.benchmarks.core.status_checks import max_rel_err, rel_err_peer_outlier

    cells = {"a": Cell(OK)}
    checks = [max_rel_err(1e-2), rel_err_peer_outlier(10)]
    _refine_fd_check(_fd_view({"a": 1e-5}), cells, checks)
    assert cells["a"].limits == {"rel_err": 1e-2}


def test_forward_limits_skip_single_point_bounds():
    from mosaic.benchmarks.core.status import _refine_forward
    from mosaic.benchmarks.core.status_checks import max_error

    view = {"by_solver": {"a": {"16": {"error": 0.1, "valid": True}}}}
    cells = {"a": Cell(OK)}
    _refine_forward(view, cells, [max_error(0.5, at=16)])
    assert cells["a"].limits == {}
    _refine_forward(view, cells, [max_error(0.5)])
    assert cells["a"].limits == {"fwd_error": 0.5}
    cells = {"a": Cell(OK)}
    _refine_forward(view, cells, [max_error(0.5)], error_metric="rel_err")
    assert cells["a"].limits == {"rel_err": 0.5}


def test_recovery_limit_and_hand_written_checks():
    from mosaic.benchmarks.core.status import _refine_recovery
    from mosaic.benchmarks.core.status_checks import max_final_ratio

    view = {"by_solver": {"a": {"loss": [1.0, 0.1]}}}
    cells = {"a": Cell(OK)}
    _refine_recovery(view, cells, [lambda s: None, max_final_ratio(0.5)])
    assert cells["a"].limits == {"final_ratio": 0.5}


# ── links to the charts ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("problem", "label", "path"),
    [
        (
            "ns-grid",
            "forward/agreement/tgv",
            "results/ns-2d-periodic.html#exp-forward-agreement-tgv",
        ),
        (
            "ns-grid",
            "optimization/drag_opt",
            "results/ns-2d-cylinder.html#exp-optimization-drag-opt",
        ),
        ("ns-3d-grid", "cost/vjp_cost", "results/ns-3d.html#suite-cost"),
        ("unknown", "cost/vjp_cost", None),
    ],
)
def test_results_path(problem, label, path):
    from mosaic.benchmarks.core.interventions import results_path

    assert results_path(problem, label) == path


def test_diff_links_experiments_to_their_charts_only_with_a_docs_url():
    old = _snap({"s": _cell(points=_times(n64=1.0))})
    new = _snap({"s": _cell(points=_times(n64=2.0))})
    d = diff_snapshots(old, new)
    linked = render_diff_markdown(d, docs_url="https://docs.example/pr-1/")
    assert (
        "`ns-grid` · [`cost/spatial_cost`]"
        "(https://docs.example/pr-1/results/ns-2d-periodic.html#suite-cost)" in linked
    )
    assert "](" not in render_diff_markdown(d)
