# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``benchmarks.core.runner``.

Covers behaviour reachable without a real Tesseract container:
- the ``MOSAIC_TESSERACT_TIMEOUT`` env-var contract,
- ``safe_apply`` / ``safe_apply_with_state`` error handling (missing output
  key, non-finite arrays, exception propagation, TimeoutError messaging,
  per-thread error storage cleared on success),
- the pure helper ``image_tags_no_build``, and
- which GPU a serial ``run_with_gpu_pool`` samples VRAM on.
"""

from __future__ import annotations

import contextlib
import importlib
import threading

import jax.numpy as jnp
import pytest

from mosaic.benchmarks.core import hardware, runner
from mosaic.benchmarks.core.harness import classify_failure

# ── Module-level constants ────────────────────────────────────────────────────


def test_tesseract_timeout_default_is_1200():
    """Default timeout is 20 minutes when the env var is unset."""
    # The module-level constant is captured at import time, so this test
    # documents the *baseline* value the codebase ships with. A separate test
    # below verifies the env-var override mechanism via reload.
    assert runner.MOSAIC_TESSERACT_TIMEOUT == 1200.0


def test_tesseract_timeout_env_var_override(monkeypatch):
    """MOSAIC_TESSERACT_TIMEOUT overrides the default after a module reload."""
    monkeypatch.setenv("MOSAIC_TESSERACT_TIMEOUT", "42.5")
    reloaded = importlib.reload(runner)
    try:
        assert reloaded.MOSAIC_TESSERACT_TIMEOUT == 42.5
    finally:
        # Restore the original module state for the rest of the suite.
        monkeypatch.delenv("MOSAIC_TESSERACT_TIMEOUT", raising=False)
        importlib.reload(runner)


def test_connect_timeout_is_short():
    """Connect timeout is always short — a slow connect means the container died."""
    assert runner._MOSAIC_TESSERACT_CONNECT_TIMEOUT == 30.0


def test_timeout_tuple_matches_components():
    """The pre-built (connect, read) tuple matches the individual constants."""
    assert runner.MOSAIC_TESSERACT_TIMEOUT_TUPLE == (
        runner._MOSAIC_TESSERACT_CONNECT_TIMEOUT,
        runner.MOSAIC_TESSERACT_TIMEOUT,
    )


# ── safe_apply_with_state: success paths ─────────────────────────────────────


def test_safe_apply_with_state_success_returns_array_only(monkeypatch):
    """Happy path with no state keys returns the primary array and an empty dict."""
    arr = jnp.array([1.0, 2.0, 3.0])

    def fake_apply(t, inputs):
        return {"result": arr}

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    out_arr, state = runner.safe_apply_with_state(
        t=None, inputs={}, output_key="result", state_keys=[]
    )
    assert out_arr is not None
    assert jnp.array_equal(out_arr, arr)
    assert state == {}


def test_safe_apply_with_state_returns_state_arrays(monkeypatch):
    """state_keys come back as jax arrays for downstream threading."""

    def fake_apply(t, inputs):
        return {
            "result": jnp.zeros(3),
            "velocity": jnp.array([1.0, 2.0]),
            "pressure": jnp.array([10.0]),
        }

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    _, state = runner.safe_apply_with_state(
        None, {}, "result", state_keys=["velocity", "pressure"]
    )
    assert set(state.keys()) == {"velocity", "pressure"}
    assert jnp.array_equal(state["velocity"], jnp.array([1.0, 2.0]))


# ── safe_apply_with_state: failure paths ─────────────────────────────────────


def test_safe_apply_with_state_missing_output_key(monkeypatch):
    """When output_key isn't in the response, returns (None, {}) and
    records the error message in thread-local state.
    """

    def fake_apply(t, inputs):
        return {"other_key": jnp.zeros(3)}

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    arr, state = runner.safe_apply_with_state(None, {}, "result")
    assert arr is None
    assert state == {}
    err = runner.get_last_apply_error()
    assert err is not None
    assert "output_key 'result'" in err
    assert "other_key" in err  # surfaces the available keys for debugging


def test_safe_apply_with_state_non_finite_array(monkeypatch):
    """A NaN/inf in the primary array means failure — returns (None, {})
    and records the non-finite counts as the error, classified as ``nan``.
    """

    def fake_apply(t, inputs):
        return {"result": jnp.array([1.0, float("nan"), float("inf"), float("nan")])}

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    arr, state = runner.safe_apply_with_state(None, {}, "result")
    assert arr is None
    assert state == {}
    err = runner.get_last_apply_error()
    assert err == "solver output 'result' is not finite (2 NaN, 1 Inf of 4 values)"
    assert classify_failure("", err) == "nan"


def test_safe_apply_with_state_success_clears_previous_error(monkeypatch):
    """A successful call clears the slot, so a later failure is never blamed
    on an earlier call's error.
    """
    outputs = iter([RuntimeError("earlier crash"), {"result": jnp.ones(2)}])

    def fake_apply(t, inputs):
        out = next(outputs)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    runner.safe_apply(None, {}, "result")
    assert "earlier crash" in runner.get_last_apply_error()
    assert runner.safe_apply(None, {}, "result") is not None
    assert runner.get_last_apply_error() is None


def test_safe_apply_with_state_exception_wraps_error(monkeypatch):
    """Generic exception is caught, msg stored in thread-local, None returned."""

    def fake_apply(t, inputs):
        raise RuntimeError("solver crashed mid-step")

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    # Clear any prior state from this thread
    if hasattr(runner._tl, "last_apply_error"):
        del runner._tl.last_apply_error

    arr, _ = runner.safe_apply_with_state(None, {}, "result")
    assert arr is None
    err = runner.get_last_apply_error()
    assert err is not None
    assert "RuntimeError" in err
    assert "solver crashed mid-step" in err


def test_safe_apply_with_state_timeout_error_includes_duration(monkeypatch):
    """TimeoutError gets a specialised message mentioning the timeout budget."""

    def fake_apply(t, inputs):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    arr, _ = runner.safe_apply_with_state(None, {}, "result")
    assert arr is None
    err = runner.get_last_apply_error()
    assert err is not None
    assert "TimeoutError" in err
    assert "did not respond within" in err
    assert "1200" in err  # the default MOSAIC_TESSERACT_TIMEOUT


def test_get_last_apply_error_is_thread_local(monkeypatch):
    """Errors recorded on one thread must not leak into another thread."""

    def fake_apply(t, inputs):
        raise RuntimeError("thread-A error")

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)

    # Clear state on the main (this) thread before the experiment.
    if hasattr(runner._tl, "last_apply_error"):
        del runner._tl.last_apply_error

    # Run safe_apply on a side thread; capture what get_last_apply_error
    # returns from that *same* thread and from the main thread.
    seen_from_worker: dict = {}

    def worker():
        runner.safe_apply(None, {}, "result")
        seen_from_worker["err"] = runner.get_last_apply_error()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert seen_from_worker["err"] is not None
    assert "thread-A error" in seen_from_worker["err"]
    # Main thread never called safe_apply, so its TLS slot is still empty.
    assert runner.get_last_apply_error() is None


# ── safe_apply (thin wrapper) ─────────────────────────────────────────────────


def test_safe_apply_returns_only_primary_array(monkeypatch):
    """safe_apply is the array-only wrapper around safe_apply_with_state.

    The thin wrapper exists so callers that only need the primary array don't
    have to destructure a 3-tuple. Pinning the return type (jax.Array, not
    tuple) guards against an inadvertent API change.
    """
    arr = jnp.array([4.0, 5.0])

    def fake_apply(t, inputs):
        return {"result": arr}

    monkeypatch.setattr(runner, "_apply_tesseract_with_deadline", fake_apply)
    out = runner.safe_apply(None, {}, "result")
    assert not isinstance(out, tuple), "safe_apply must unwrap the 3-tuple"
    assert jnp.array_equal(out, arr)


# ── image_tags_no_build ───────────────────────────────────────────────────────


def test_image_tags_no_build_uses_explicit_image_tag(tmp_path):
    """When SolverSpec.image_tag is set, image_tags_no_build returns it verbatim."""
    from mosaic.benchmarks.core.config import Problem, SolverSpec

    spec = SolverSpec(
        dir="my-solver",
        name="my_solver",
        backend="jax",
        family="spectral",
        scheme="dummy",
        color="#000000",
        linestyle=None,
        marker=None,
        ad_strategy="autodiff",
        differentiable=True,
        uses_gpu=False,
        internal_dtype="float32",
        description="",
        doc_url="",
        image_tag="explicit:tag42",
    )
    cfg = Problem.__new__(Problem)
    cfg.solvers = [spec]
    cfg.tesseract_dir = tmp_path

    tags = runner.image_tags_no_build(cfg)
    assert tags == {"my_solver": "explicit:tag42"}


def test_image_tags_no_build_reads_yaml_name_field(tmp_path):
    """When image_tag isn't set, the image name is read from tesseract_config.yaml."""
    from mosaic.benchmarks.core.config import Problem, SolverSpec

    # Build a fake tesseract dir layout: <tmp>/<solver_dir>/tesseract_config.yaml
    solver_dir = tmp_path / "fancy-solver"
    solver_dir.mkdir()
    (solver_dir / "tesseract_config.yaml").write_text(
        "name: fancy_image\nversion: '0.1.0'\n"
    )

    spec = SolverSpec(
        dir="fancy-solver",
        name="fancy",
        backend="jax",
        family="",
        scheme="",
        color="#000000",
        linestyle=None,
        marker=None,
        ad_strategy=None,
        differentiable=False,
        uses_gpu=False,
        internal_dtype="float32",
        description="",
        doc_url="",
        image_tag="",  # empty → trigger yaml-lookup branch
    )
    cfg = Problem.__new__(Problem)
    cfg.solvers = [spec]
    cfg.tesseract_dir = tmp_path

    tags = runner.image_tags_no_build(cfg)
    assert tags == {"fancy": "fancy_image:latest"}


def test_image_tags_no_build_falls_back_to_dir_name(tmp_path):
    """When no yaml and no image_tag, fall back to <dir>:latest."""
    from mosaic.benchmarks.core.config import Problem, SolverSpec

    spec = SolverSpec(
        dir="lonely-solver",
        name="lonely",
        backend="jax",
        family="",
        scheme="",
        color="#000000",
        linestyle=None,
        marker=None,
        ad_strategy=None,
        differentiable=False,
        uses_gpu=False,
        internal_dtype="float32",
        description="",
        doc_url="",
        image_tag="",
    )
    cfg = Problem.__new__(Problem)
    cfg.solvers = [spec]
    cfg.tesseract_dir = tmp_path  # no subdir created, so no yaml exists

    tags = runner.image_tags_no_build(cfg)
    assert tags == {"lonely": "lonely-solver:latest"}


# ── per_solver_loop ───────────────────────────────────────────────────────────


def _make_dummy_cfg(names: list[str]):
    """Tiny Problem stub with the minimal surface ``per_solver_loop`` reads."""
    from mosaic.benchmarks.core.config import Problem, SolverSpec

    cfg = Problem.__new__(Problem)
    cfg.solvers = [
        SolverSpec(
            dir=f"{n}-dir",
            name=n,
            backend="jax",
            family="",
            scheme="",
            color="#123456",
            linestyle=None,
            marker=None,
            ad_strategy=None,
            differentiable=False,
            uses_gpu=False,
            internal_dtype="float32",
            description="",
            doc_url="",
            image_tag=f"{n}:latest",
        )
        for n in names
    ]
    return cfg


def test_per_solver_loop_records_wall_times_for_each_solver(monkeypatch):
    """The helper returns ``{name: wall_seconds}`` populated by the wrapper.

    Patches ``run_with_gpu_pool`` to call the per-solver wrapper synchronously
    so we don't need Docker; verifies that every successful work_one invocation
    has a positive wall-time entry in the returned dict.
    """
    cfg = _make_dummy_cfg(["a", "b"])
    tags = {"a": "a:latest", "b": "b:latest"}
    seen: list[str] = []

    def _fake_pool(solver_names, _tags, fn, gpu_ids=None, on_error=None):
        for n in solver_names:
            fn(n, object())

    monkeypatch.setattr(runner, "run_with_gpu_pool", _fake_pool)

    def work(name, _t):
        seen.append(name)

    wall = runner.per_solver_loop(cfg, tags, ["a", "b"], work)
    assert seen == ["a", "b"]
    assert set(wall) == {"a", "b"}
    assert all(v >= 0 for v in wall.values())


def test_per_solver_loop_catch_swallows_exceptions(monkeypatch):
    """When ``catch=True``, a failing solver leaves its entry out of wall_times.

    The other (successful) solver's wall-time entry must still appear so the
    caller can report partial progress (the gradient harnesses rely on this).
    """
    cfg = _make_dummy_cfg(["good", "bad"])
    tags = {"good": "g:latest", "bad": "b:latest"}

    def _fake_pool(solver_names, _tags, fn, gpu_ids=None, on_error=None):
        for n in solver_names:
            fn(n, object())

    monkeypatch.setattr(runner, "run_with_gpu_pool", _fake_pool)

    def work(name, _t):
        if name == "bad":
            raise RuntimeError("boom")

    wall = runner.per_solver_loop(
        cfg, tags, ["good", "bad"], work, catch=True, catch_label="VJP failed"
    )
    assert "good" in wall
    assert "bad" not in wall


def test_per_solver_loop_catch_false_reraises(monkeypatch):
    """``catch=False`` (default) lets worker exceptions propagate to the caller."""
    cfg = _make_dummy_cfg(["x"])
    tags = {"x": "x:latest"}

    def _fake_pool(solver_names, _tags, fn, gpu_ids=None, on_error=None):
        for n in solver_names:
            fn(n, object())

    monkeypatch.setattr(runner, "run_with_gpu_pool", _fake_pool)

    def work(_name, _t):
        raise RuntimeError("fatal")

    with pytest.raises(RuntimeError, match="fatal"):
        runner.per_solver_loop(cfg, tags, ["x"], work)


# ── Problem.add_experiment: auto-sweep vs sweep_mode="none" ──────────────────


def _extract_runs_from_experiment(exp) -> list[dict]:
    """Pull the ``runs`` payload baked into the registered experiment's closure.

    ``Problem._register_one_experiment`` stashes the per-experiment kwargs
    (after :meth:`_normalize_run_shorthand`) into the registered closure as
    the ``_kw`` default argument; reading that back is the easiest way to
    assert what the kernel will see at ``ctx.run`` without spinning up a
    real solver.
    """
    import inspect

    sig = inspect.signature(exp.fn)
    kw = sig.parameters["_kw"].default
    return kw["runs"]


def test_add_experiment_sweep_mode_none_preserves_list_payload(tmp_path):
    """A ``sweep_mode="none"`` kernel sees its list-valued config field intact.

    Regression for the auto-sweep bug: ``_normalize_run_shorthand`` used to
    auto-detect any list nested one level inside a dict kwarg as a sweep
    axis, replace it with a scalar placeholder, and stash the original list
    under ``run["sweep"]``. The runner ignores ``run["sweep"]`` for
    ``sweep_mode="none"`` kernels, so the kernel would read the placeholder
    scalar at ``ctx.run["fd"]["eps_values"]`` and crash on
    ``for eps in 5.0``. The list must be passed through verbatim.
    """
    from mosaic.benchmarks.core.config import Problem
    from mosaic.benchmarks.core.experiment import kernel

    @kernel(sweep_mode="none")
    def fake_fd_check(t, ctx):  # pragma: no cover — not invoked
        return {"metrics": {}}

    problem = Problem.__new__(Problem)
    problem.experiments = {}
    problem.make_ic = {}
    problem.error_fn = lambda *a, **kw: 0.0
    problem.output_key = "result"
    problem.ic_key = "v0"
    problem.domain_extent = 1.0
    problem.resolution_key = "N"
    problem.reference = None

    problem.add_experiment(
        "gradient/fd_check",
        fake_fd_check,
        ic={"name": "multimode", "seed": 42},
        physics={"N": 16, "nu": 0.001, "dt": 0.05, "steps": 20},
        fd={"eps_values": [5e0, 1e0, 1e-1, 1e-2, 1e-3, 1e-4], "n_dirs": 20},
    )

    runs = _extract_runs_from_experiment(problem.experiments["gradient/fd_check"])
    assert len(runs) == 1
    run = runs[0]
    # The kernel reads eps_values off ctx.run["fd"]["eps_values"] — must stay a list.
    assert run["fd"]["eps_values"] == [5e0, 1e0, 1e-1, 1e-2, 1e-3, 1e-4], (
        "sweep_mode='none' kernel had its list-valued fd.eps_values replaced "
        f"with a scalar placeholder: {run['fd']['eps_values']!r}"
    )
    # And no synthetic sweep block should be injected — the runner ignores it
    # for sweep_mode='none' anyway, but a stray entry implies the placeholder
    # substitution ran and would silently shadow the list.
    assert "sweep" not in run, (
        f"sweep_mode='none' kernel got an auto-injected sweep block: {run.get('sweep')!r}"
    )


def test_add_experiment_sweep_mode_default_still_auto_sweeps(tmp_path):
    """``sweep_mode="default"`` kernels keep the auto-sweep behaviour.

    Companion to the regression above: the fix must be scoped to
    ``sweep_mode="none"`` kernels — auto-sweep is the documented happy path
    for ``sweep_mode="default"`` / ``"limits"`` kernels (``param_sweep``,
    ``horizon_sweep_limits``).
    """
    from mosaic.benchmarks.core.config import Problem
    from mosaic.benchmarks.core.experiment import kernel

    @kernel(sweep_mode="default")
    def fake_param_sweep(t, ctx):  # pragma: no cover — not invoked
        return {"metrics": {}}

    problem = Problem.__new__(Problem)
    problem.experiments = {}
    problem.make_ic = {}
    problem.error_fn = lambda *a, **kw: 0.0
    problem.output_key = "result"
    problem.ic_key = "v0"
    problem.domain_extent = 1.0
    problem.resolution_key = "N"
    problem.reference = None

    problem.add_experiment(
        "gradient/param_sweep",
        fake_param_sweep,
        ic={"name": "multimode", "seed": 42},
        physics={"N": 16, "dt": 0.05, "steps": 200, "nu": [0.05, 0.01, 0.005, 0.001]},
    )

    runs = _extract_runs_from_experiment(problem.experiments["gradient/param_sweep"])
    assert len(runs) == 1
    run = runs[0]
    # Auto-sweep: physics.nu list collapses to scalar placeholder + sweep block.
    assert run["physics"]["nu"] == 0.05
    assert run["sweep"] == {"key": "nu", "values": [0.05, 0.01, 0.005, 0.001]}


def test_run_suite_draws_the_plot_of_a_fanned_out_experiment(monkeypatch, tmp_path):
    """A plot registered on ``agreement`` is drawn once its per-IC runs finish."""
    monkeypatch.setenv("MOSAIC_RESULTS_DIR", str(tmp_path))
    cfg = _make_dummy_cfg(["x"])
    cfg.name = "test_problem"
    drawn = []

    runner.run_suite(
        cfg,
        {},
        {
            "agreement/tgv": lambda *a, **kw: {},
            "agreement/multimode": lambda *a, **kw: {},
        },
        plot_fns={"agreement": lambda _cfg, **kw: drawn.append(kw)},
        suite_name="forward",
    )

    assert drawn == [{"suffix": ""}]


# ── Docker setup diagnostics ──────────────────────────────────────────────────
#
# The three failure modes a first-time user hits, plus the two ways the hint
# could do harm: firing on an unrelated error, or replacing the raw detail.


@pytest.fixture
def uncached_daemon(monkeypatch):
    """Clear the process-wide daemon probe cache around a test."""
    monkeypatch.setattr(runner, "_daemon_reachable", None)
    yield
    monkeypatch.setattr(runner, "_daemon_reachable", None)


@pytest.fixture
def daemon_up(monkeypatch):
    """Pretend the Docker daemon answers, so the probe is not the deciding factor."""
    monkeypatch.setattr(runner, "_docker_daemon_reachable", lambda: True)


@pytest.fixture
def daemon_down(monkeypatch):
    """Pretend the Docker daemon is unreachable."""
    monkeypatch.setattr(runner, "_docker_daemon_reachable", lambda: False)


def test_hint_gpu_runtime_missing(daemon_up):
    """The CDI error Docker Desktop emits without an NVIDIA runtime is recognised."""
    exc = RuntimeError(
        "docker: Error response from daemon: failed to discover GPU vendor "
        "from CDI: no known GPU vendor found"
    )
    hint = runner._docker_setup_hint(exc)
    assert hint is not None
    assert "--gpus none" in hint
    assert "NVIDIA Container Toolkit" in hint


def test_hint_gpu_runtime_checked_before_daemon(daemon_down):
    """A GPU error stays a GPU error even when the daemon probe also fails.

    The probe shells out, so a host mid-restart can report both. The GPU
    marker is the more specific signal and must win.
    """
    exc = RuntimeError("could not select device driver with capabilities: [[gpu]]")
    assert "NVIDIA" in (runner._docker_setup_hint(exc) or "")


def test_hint_daemon_down_beats_image_not_found(daemon_down):
    """A dead daemon is reported as such, not as a missing image.

    tesseract_core's ``Images.get`` cannot tell "no daemon" from "no such
    image" — ``docker inspect`` fails either way — so it raises ImageNotFound
    for both. Telling the user to rebuild would send them down a dead end.
    """
    exc = RuntimeError("Image navier-stokes-jax:latest not found.")
    hint = runner._docker_setup_hint(exc)
    assert hint is not None
    assert "daemon is not reachable" in hint
    assert "--no-build" not in hint


def test_hint_missing_image_when_daemon_is_up(daemon_up):
    """With the daemon answering, a not-found really is a missing image."""
    exc = RuntimeError("Image navier-stokes-jax:latest not found.")
    hint = runner._docker_setup_hint(exc)
    assert hint is not None
    assert "--no-build" in hint


def test_hint_none_for_unrecognised_error(daemon_up):
    """An unrelated failure gets no hint — a wrong guess is worse than none."""
    exc = ValueError("solver returned a non-finite Jacobian")
    assert runner._docker_setup_hint(exc) is None


def test_hint_reads_exception_type_not_just_message(daemon_up):
    """Classification also sees the type name, which is where ImageNotFound lives."""

    class ImageNotFound(Exception):
        pass

    hint = runner._docker_setup_hint(ImageNotFound("navier-stokes-jax:latest"))
    assert hint is not None
    assert "--no-build" in hint


GPU_ERROR = (
    "docker: Error response from daemon: failed to discover GPU vendor from CDI: "
    "no known GPU vendor found"
)


@pytest.fixture
def no_pending_hints(monkeypatch):
    """Isolate the process-wide hint accumulator around a test."""
    monkeypatch.setattr(runner, "_pending_hints", {})
    yield


def _flat(capsys):
    """Collapse whitespace — rich hard-wraps at terminal width."""
    return " ".join(capsys.readouterr().out.split())


def test_warn_prints_the_raw_error_and_defers_the_hint(
    daemon_up, no_pending_hints, capsys
):
    """The per-solver line is the raw error; the hint waits for the summary."""
    runner._warn_docker_failure("jax_cfd failed: ", RuntimeError(GPU_ERROR), "jax_cfd")
    out = _flat(capsys)
    assert "jax_cfd failed: docker: Error response from daemon" in out
    assert "failed to discover GPU vendor" in out
    # The advice is collected, not printed inline.
    assert "NVIDIA container runtime" not in out
    assert runner._pending_hints


def test_warn_falls_back_to_raw_error_only(daemon_up, no_pending_hints, capsys):
    """With no hint, output is exactly what it was before this change."""
    runner._warn_docker_failure("jax_cfd failed: ", ValueError("boom"), "jax_cfd")
    assert "jax_cfd failed: boom" in _flat(capsys)
    assert runner._pending_hints == {}


def test_one_cause_across_many_solvers_reports_the_hint_once(
    daemon_up, no_pending_hints, capsys
):
    """The GPU pool fails every solver at once; the advice should not repeat.

    This is the whole point of deferring: a per-solver hint would print the
    same paragraph once per solver and bury the line that differs.
    """
    for name in ("jax_cfd", "phiflow", "warp_ns"):
        runner._warn_docker_failure(f"{name} failed: ", RuntimeError(GPU_ERROR), name)
    capsys.readouterr()

    runner.flush_docker_hints()
    out = _flat(capsys)
    assert out.count("NVIDIA container runtime") == 1
    assert "jax_cfd, phiflow, warp_ns:" in out


def test_distinct_causes_are_grouped_separately(daemon_up, no_pending_hints, capsys):
    """A solver that failed for another reason stays visible, not lumped in."""
    runner._warn_docker_failure("jax_cfd failed: ", RuntimeError(GPU_ERROR), "jax_cfd")
    runner._warn_docker_failure(
        "xlb failed: ", RuntimeError("Image xlb:latest not found."), "xlb"
    )
    capsys.readouterr()

    runner.flush_docker_hints()
    out = _flat(capsys)
    assert "jax_cfd: no NVIDIA container runtime" in out
    assert "xlb: the solver image is missing" in out


def test_repeated_failure_names_the_solver_once(daemon_up, no_pending_hints, capsys):
    """A solver failing twice (build, then run) is not listed twice."""
    for _ in range(3):
        runner._warn_docker_failure(
            "jax_cfd failed: ", RuntimeError(GPU_ERROR), "jax_cfd"
        )
    capsys.readouterr()

    runner.flush_docker_hints()
    assert _flat(capsys).count("jax_cfd") == 1


def test_flush_is_a_noop_and_drains(daemon_up, no_pending_hints, capsys):
    """Callers flush unconditionally, and a later pool does not re-report."""
    runner.flush_docker_hints()
    assert _flat(capsys) == ""

    runner._warn_docker_failure("jax_cfd failed: ", RuntimeError(GPU_ERROR), "jax_cfd")
    capsys.readouterr()
    runner.flush_docker_hints()
    assert "NVIDIA container runtime" in _flat(capsys)

    runner.flush_docker_hints()
    assert _flat(capsys) == ""


def test_accumulator_is_safe_under_the_gpu_pool(daemon_up, no_pending_hints, capsys):
    """The parallel path calls this from ThreadPoolExecutor workers."""
    import concurrent.futures

    names = [f"solver_{i}" for i in range(24)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda n: runner._warn_docker_failure(
                    f"{n} failed: ", RuntimeError(GPU_ERROR), n
                ),
                names,
            )
        )
    capsys.readouterr()

    runner.flush_docker_hints()
    out = _flat(capsys)
    assert out.count("NVIDIA container runtime") == 1
    for n in names:
        assert n in out


def test_daemon_probe_false_when_docker_binary_is_absent(monkeypatch):
    """A missing docker executable reads as unreachable, not as a crash."""

    def no_binary(*_args, **_kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(runner.subprocess, "run", no_binary)
    assert runner._probe_docker_daemon() is False


def test_daemon_probe_false_on_timeout(monkeypatch):
    """A hung probe reads as unreachable rather than hanging the run."""

    def hangs(*_args, **_kwargs):
        raise runner.subprocess.TimeoutExpired(cmd="docker info", timeout=5.0)

    monkeypatch.setattr(runner.subprocess, "run", hangs)
    assert runner._probe_docker_daemon() is False


def test_daemon_probe_is_cached(monkeypatch, uncached_daemon):
    """The daemon is probed once, not once per failing solver.

    The GPU pool fails every solver at the same instant, so an uncached probe
    would add one subprocess per failure to an already-failing run.
    """
    calls = []

    def counting_probe():
        calls.append(1)
        return False

    monkeypatch.setattr(runner, "_probe_docker_daemon", counting_probe)
    assert runner._docker_daemon_reachable() is False
    assert runner._docker_daemon_reachable() is False
    assert runner._docker_daemon_reachable() is False
    assert len(calls) == 1


def test_tracked_tesseract_tracks_the_served_container_by_name(monkeypatch):
    """The container name comes from the public ``container_info()``.

    tesseract-core 1.14 keeps the served container as an object rather than a
    dict, so reading the private ``_serve_context`` as a mapping raised
    ``'Container' object has no attribute 'get'`` for every solver.
    """

    class Container:
        name = "tesseract-abc123"

        def __init__(self):
            self.attrs = {"Config": {"Env": ["PATH=/usr/bin", "OMP_NUM_THREADS=1"]}}

    class FakeTesseract:
        _serve_context = Container()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def container_info(self):
            return self._serve_context

    monkeypatch.setattr(runner.Tesseract, "from_image", lambda *a, **k: FakeTesseract())
    monkeypatch.setattr(hardware, "_container_thread_env", {})
    with runner._tracked_tesseract("solver:latest", None, None):
        assert "tesseract-abc123" in runner._live_containers
    assert "tesseract-abc123" not in runner._live_containers
    # The container's thread settings, from its docker inspect config.
    assert hardware._container_thread_env == {"solver:latest": {"OMP_NUM_THREADS": "1"}}


# ── Dead containers ───────────────────────────────────────────────────────────


class _StoppedContainer:
    """A container as ``docker inspect`` reports it after it stopped."""

    def __init__(self, name: str, state: dict | None, *, running: bool = False):
        self.name = name
        self.attrs = {"State": state or {}}
        self._running = running

    def wait(self, timeout=None):
        if self._running:
            raise TimeoutError
        return {"StatusCode": self.attrs["State"].get("ExitCode")}

    def reload(self):
        pass


class _ServedTesseract:
    """Serves a new ``_StoppedContainer`` each time, like ``Tesseract.serve``."""

    def __init__(self, state: dict | None = None, logs: str = "", running=False):
        self._state, self._logs, self._running = state, logs, running
        self.served = 0
        self._container = None
        self.serve()

    def serve(self):
        self.served += 1
        self._container = _StoppedContainer(
            f"tesseract-{self.served}", self._state, running=self._running
        )

    def teardown(self):
        self._container = None

    def container_info(self):
        if self._container is None:
            raise RuntimeError("not served")
        return self._container

    def server_logs(self):
        return self._logs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._container = None


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"ExitCode": 1}, "container exited with code 1"),
        ({"ExitCode": 134}, "container exited with code 134 (SIGABRT)"),
        ({"ExitCode": 139}, "container exited with code 139 (SIGSEGV)"),
        (
            {"ExitCode": 137, "OOMKilled": True},
            (
                "container exited with code 137 (SIGKILL), "
                "killed by Docker for exceeding its memory limit"
            ),
        ),
        (
            {"ExitCode": 255, "Error": "no such device"},
            "container exited with code 255; Docker reported: no such device",
        ),
    ],
)
def test_describe_exit(state, expected):
    assert runner._describe_exit(state) == expected


def test_death_report_has_the_exit_and_the_end_of_the_log():
    logs = "\n".join(f"line {i}" for i in range(100))
    t = _ServedTesseract({"ExitCode": 134}, logs)
    report = runner.container_death_report(t)
    assert report["container_exit"] == "container exited with code 134 (SIGABRT)"
    log_lines = report["container_log"].splitlines()
    assert len(log_lines) == runner._CONTAINER_LOG_TAIL_LINES
    assert log_lines[-1] == "line 99"


def test_death_report_says_when_the_container_is_still_running(monkeypatch):
    monkeypatch.setattr(runner, "_CONTAINER_EXIT_WAIT_S", 0.0)
    report = runner.container_death_report(_ServedTesseract(logs="x", running=True))
    assert report["container_exit"].startswith("container still running")


def test_death_report_is_none_without_a_container():
    class InProcess:
        def container_info(self):
            raise RuntimeError("only available with from_image")

    assert runner.container_death_report(InProcess()) is None


def test_restarted_container_is_tracked_and_removed_on_exit(monkeypatch):
    t = _ServedTesseract({"ExitCode": 137})
    monkeypatch.setattr(runner.Tesseract, "from_image", lambda *a, **k: t)
    with runner._tracked_tesseract("solver:latest", None, None):
        assert "tesseract-1" in runner._live_containers
        runner.restart_container(t)
        assert t.served == 2
        assert "tesseract-1" not in runner._live_containers
        assert "tesseract-2" in runner._live_containers
    assert "tesseract-2" not in runner._live_containers


# ── Serial runs: which GPU's memory is sampled ────────────────────────────────


@pytest.fixture
def serial_gpu_ids(monkeypatch):
    """Run ``run_with_gpu_pool`` serially on a host with *n* GPUs; return each solver's ``gpu_id``."""

    @contextlib.contextmanager
    def fake_tesseract(_tag, _gpus, _args):
        yield object()

    monkeypatch.setattr(runner, "_tracked_tesseract", fake_tesseract)

    def run(n_gpus: int, gpu_ids: list[str] | None) -> list:
        monkeypatch.setattr(runner, "gpu_count", lambda: n_gpus)
        runner._serial_vram_device.cache_clear()
        seen: list = []
        runner.run_with_gpu_pool(
            ["a", "b"],
            {"a": "a:latest", "b": "b:latest"},
            lambda _name, _t: seen.append(runner.current_worker_context().gpu_id),
            gpu_ids=gpu_ids,
        )
        return seen

    yield run
    runner._serial_vram_device.cache_clear()


def test_serial_run_samples_the_only_gpu(serial_gpu_ids):
    assert serial_gpu_ids(1, None) == [0, 0]


def test_serial_run_with_several_gpus_samples_none_and_warns(serial_gpu_ids, capsys):
    assert serial_gpu_ids(2, None) == [None, None]
    assert "VRAM is not recorded" in capsys.readouterr().out


def test_cpu_only_and_gpu_less_serial_runs_sample_no_gpu(serial_gpu_ids, capsys):
    assert serial_gpu_ids(1, []) == [None, None]
    assert serial_gpu_ids(0, None) == [None, None]
    assert "VRAM is not recorded" not in capsys.readouterr().out
