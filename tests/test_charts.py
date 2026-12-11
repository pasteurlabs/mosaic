# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Altair chart builders behind the result plots."""

from __future__ import annotations

import json

import pytest

from mosaic.benchmarks.problems.shared.plots.charts import builders
from mosaic.benchmarks.problems.shared.plots.charts.common import (
    Ctx,
    field_cells,
    log_axis,
)

# Every PNG stem the results pages show (docs/scripts/generate_results.py).
EXPECTED = {
    "agreement",
    "analytic_check",
    "best_eps_vs_param",
    "conductivity_recovery_convergence",
    "convergence_curves",
    "cost",
    "curves",
    "drag_opt",
    "drag_opt_fields",
    "fd_check",
    "fields_raw",
    "gradient_fields",
    "horizon_sweep",
    "horizon_sweep_limits",
    "ics",
    "jacobian_svd_comparison",
    "physical_accuracy",
    "topopt",
    "topopt_3d",
    "topopt_fields",
    # Animations (last frame as PNG, slider on the web)
    "drag_opt_evolution",
    "recovery_evolution",
    "topopt_evolution_FEniCS",
}


def test_every_plot_has_a_builder():
    assert set(builders()) >= EXPECTED


def test_log_axis_labels_decades():
    axis = log_axis("ε", lo=-2, hi=1).to_dict()
    assert axis["values"] == [0.01, 0.1, 1.0, 10.0]
    assert "'10⁻²'" in axis["labelExpr"]


def test_field_cells_orientation_and_subsampling():
    import numpy as np

    arr = np.arange(6.0).reshape(2, 3)  # first index → x (i), second → y (j)
    df = field_cells(arr)
    assert df.loc[(df.i == 1) & (df.j == 2), "value"].item() == 5.0
    big = field_cells(np.zeros((256, 128)))
    assert big["i"].max() + 1 <= 64


@pytest.mark.parametrize("sweep_key", ["steps", "perturb_sigma"])
def test_convergence_curves_reads_stored_sweep(tmp_path, sweep_key):
    from mosaic.benchmarks.core.experiment import (
        _build_result_envelope,
        _flatten_by_solver,
    )
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared.plots.charts.optimization import (
        convergence_curves,
    )

    cfg = get_config("ns-3d-grid")
    metrics = {"errors": [1.0, 0.1, 0.01], "final_ic_error": 0.2, "converged": True}
    result = _build_result_envelope(
        cfg=cfg,
        suite="optimization",
        exp_key="recovery",
        run={},
        sweep_key=sweep_key,
        sweep_values=[100],
        results=_flatten_by_solver(
            {"PhiFlow": {100: metrics}, "XLB": {100: metrics}}, sweep_key
        ),
    )
    (tmp_path / "result.json").write_text(json.dumps(result))
    ctx = Ctx("ns-3d-grid", "optimization", "recovery", tmp_path / "x.png", cfg)

    chart = convergence_curves(ctx)

    assert chart is not None
    rows = [r for ds in chart.to_dict()["datasets"].values() for r in ds]
    assert {r["solver"] for r in rows if "loss" in r} == {"PhiFlow", "XLB"}


def _cost_result(hw_key: str, hw: dict, *solvers: str) -> dict:
    entries = [
        {"solver": s, "sweep_value": "32", "metrics": {"mean": 1.0}} for s in solvers
    ]
    return {"schema_version": 1, "results": entries, "extras": {hw_key: hw}}


def test_cost_subtitle_names_each_solvers_device():
    from types import SimpleNamespace

    from mosaic.benchmarks.problems.shared.plots.charts.cost import _hardware_str

    cfg = SimpleNamespace(
        solvers=[
            SimpleNamespace(name="JAX-FEM", uses_gpu=True),
            SimpleNamespace(name="FEniCS", uses_gpu=False),
        ]
    )
    gpu_node = {
        "gpus": ["Tesla T4, 16384 MiB"],
        "cpu": "AMD EPYC 7V12 64-Core Processor",
    }
    cpu_node = {"cpu": "AMD EPYC 7763 64-Core Processor", "cpu_physical_cores": 8}

    # One machine ran everything: the CPU-only solver used the GPU node's CPU.
    # Older records have no core count.
    single = _cost_result("hardware", gpu_node, "JAX-FEM", "FEniCS")
    assert (
        _hardware_str([single], cfg)
        == "GPU solvers on Tesla T4, CPU solvers on AMD EPYC 7V12"
    )

    # CI: the CPU-only solver ran on a separate CPU node.
    split = _cost_result(
        "hardware_by_solver", {"JAX-FEM": gpu_node, "FEniCS": cpu_node}
    )
    assert (
        _hardware_str([split], cfg)
        == "GPU solvers on Tesla T4, CPU solvers on AMD EPYC 7763 (8 cores)"
    )

    # Only the CPU-only solver has a record.
    cpu_only = _cost_result("hardware", cpu_node, "FEniCS")
    assert _hardware_str([cpu_only], cfg) == "CPU solvers on AMD EPYC 7763 (8 cores)"
    assert _hardware_str([], cfg) == ""


def test_narrow_log_axis_between_preferred_ticks_renders():
    import altair as alt
    import pandas as pd
    import vl_convert as vlc

    from mosaic.benchmarks.problems.shared.plots.charts.sweeps import _log_axis_for

    values = [1.2e-5, 1.7e-5]
    axis = _log_axis_for(values, "FD error").to_dict()
    assert "labelExpr" not in axis
    assert len(axis["values"]) == 1
    assert values[0] <= axis["values"][0] <= values[1]
    chart = (
        alt.Chart(pd.DataFrame({"x": [1, 2], "y": values}))
        .mark_line()
        .encode(
            x="x:Q", y=alt.Y("y:Q", scale=alt.Scale(type="log"), axis=alt.Axis(**axis))
        )
    )
    assert vlc.vegalite_to_png(chart.to_dict()).startswith(b"\x89PNG")


def _write_result(path, problem, suite, exp_key, sweep_key, by_solver):
    from mosaic.benchmarks.core.experiment import (
        _build_result_envelope,
        _flatten_by_solver,
    )
    from mosaic.benchmarks.problems import get_config

    result = _build_result_envelope(
        cfg=get_config(problem),
        suite=suite,
        exp_key=exp_key,
        run={},
        sweep_key=sweep_key,
        sweep_values=sorted(next(iter(by_solver.values()))),
        results=_flatten_by_solver(by_solver, sweep_key),
    )
    path.mkdir(parents=True)
    (path / "result.json").write_text(json.dumps(result))


def test_debug_cost_chart_plots_the_debug_run(tmp_path, monkeypatch):
    from mosaic.benchmarks.core.io import RESULTS_DIR_ENV
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared.plots.charts.cost import ROW_TIME
    from mosaic.benchmarks.problems.shared.plots.cost import plot_cost

    monkeypatch.setenv(RESULTS_DIR_ENV, str(tmp_path))
    cost_dir = tmp_path / "ns-grid" / "cost"
    for suffix, mean in (("", 7.0), ("_debug", 0.5)):
        _write_result(
            cost_dir / f"spatial_cost{suffix}",
            "ns-grid",
            "cost",
            "spatial_cost",
            "N",
            {"PhiFlow": {64: {"mean": mean}}},
        )

    chart = plot_cost(get_config("ns-grid"), suffix="_debug", save=False)

    rows = [r for ds in chart.to_dict()["datasets"].values() for r in ds]
    assert {r["y"] for r in rows if r.get("row") == ROW_TIME} == {0.5}


def test_debug_horizon_sweep_limits_plots_the_debug_run(tmp_path, monkeypatch):
    from mosaic.benchmarks.core.io import RESULTS_DIR_ENV
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared.plots.gradient import (
        plot_horizon_sweep_limits,
    )

    monkeypatch.setenv(RESULTS_DIR_ENV, str(tmp_path))
    ok = {"status": "ok", "grad_norm": 1.0, "wall_time_s": 1.0, "vram_peak_mib": 900.0}
    _write_result(
        tmp_path / "ns-3d-grid" / "gradient" / "horizon_sweep_limits_debug",
        "ns-3d-grid",
        "gradient",
        "horizon_sweep_limits",
        "steps",
        {"PhiFlow": {40: ok, 80: ok}},
    )

    chart = plot_horizon_sweep_limits(
        get_config("ns-3d-grid"), suffix="_debug", save=False
    )

    assert chart is not None


def test_fd_check_skips_non_finite_entries(tmp_path):
    """A perturbed run that diverged leaves nulls in the stored ε sweep."""
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared.plots.charts.gradient import fd_check

    def sweep(rel_error, cosine):
        return {"rel_error": rel_error, "cosine": cosine, "fd_arr": [0.0, 0.0]}

    entries = [
        {"solver": "XLB", "metrics": {"eps_sweep": {"0.1": sweep([1e-4, 2e-4], 1.0)}}},
        {
            "solver": "PhiFlow",
            "metrics": {
                "eps_sweep": {
                    "1.0": sweep([None, None], None),
                    "0.1": sweep([0.5, None], 0.2),
                }
            },
        },
    ]
    result = {"schema_version": 1, "results": entries}
    (tmp_path / "result.json").write_text(json.dumps(result))
    ctx = Ctx(
        "ns-grid", "gradient", "fd_check", tmp_path / "x.png", get_config("ns-grid")
    )

    chart = fd_check(ctx)

    assert chart is not None
    rows = [r for ds in chart.to_dict()["datasets"].values() for r in ds]
    assert {(r["solver"], r["eps"]) for r in rows} == {("XLB", 0.1), ("PhiFlow", 0.1)}


def test_profiles_charts_one_dimensional_observables(tmp_path):
    """1-D outputs (e.g. spectra) get a curve and a residual row per solver."""
    import numpy as np

    from mosaic.benchmarks.problems.shared.plots.charts.forward import profiles

    x = np.linspace(0.0, 1.0, 16)
    np.savez(
        tmp_path / "fields.npz",
        sweep_values=np.array([0.1]),
        solver_names=np.array(["PhiFlow", "XLB"]),
        x_axis=x,
        consensus_0=np.sin(x),
        PhiFlow_0=np.sin(x),
        XLB_0=np.sin(x) + 0.01,
    )
    ctx = Ctx("ns-grid", "forward", "agreement", tmp_path / "curves.png")
    chart = profiles(ctx, ylabel="spectrum")
    assert chart is not None
    df = chart.data
    assert set(df["row"]) == {"spectrum", "Δ spectrum"}
    assert len(df) == 2 * 2 * len(x)  # two solvers, curve and residual rows
