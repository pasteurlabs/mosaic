# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Solver invocation helpers."""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import functools
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

# Lazy-optional: tesseract_core / tesseract_jax are only needed by code paths
# that actually execute solvers (build_all, solver_sweep, safe_apply, …). The
# CLI imports this module at startup for every subcommand — including plain
# filesystem-only commands like `mosaic status` that must run on lightweight
# CI hosts where tesseract_core isn't installed. Keep the imports optional so
# importing the module doesn't trigger a ModuleNotFoundError.
try:
    from tesseract_core import Tesseract
    from tesseract_jax import apply_tesseract
except ImportError:  # pragma: no cover — CI-only path
    Tesseract = None  # type: ignore[assignment]
    apply_tesseract = None  # type: ignore[assignment]


# ── Tesseract HTTP timeout ────────────────────────────────────────────────────
#
# Configurable via MOSAIC_TESSERACT_TIMEOUT env var (seconds).
# Default 1200 s (20 min) — comfortably above the longest observed healthy
# tesseract call (~300 s for fenics_ns at N=64) while fast enough that a dead
# container is detected within one experiment's runtime budget rather than
# accumulating across an overnight sweep.
#
# Connect timeout is always short (30 s) — the tesseract is already serving by
# the time we call apply (Tesseract.from_image waited for /health), so a slow
# connect means the container has gone away.
MOSAIC_TESSERACT_TIMEOUT: float = float(
    os.environ.get("MOSAIC_TESSERACT_TIMEOUT", "1200")
)
_MOSAIC_TESSERACT_CONNECT_TIMEOUT: float = 30.0
MOSAIC_TESSERACT_TIMEOUT_TUPLE: tuple[float, float] = (
    _MOSAIC_TESSERACT_CONNECT_TIMEOUT,
    MOSAIC_TESSERACT_TIMEOUT,
)

from .config import Problem  # noqa: E402
from .console import (  # noqa: E402
    console,
    make_build_progress,
    make_sweep_progress,
    print_hint,
    print_rule,
    print_skip,
    print_warn,
)
from .hardware import record_container_thread_env  # noqa: E402
from .memory import container_id_from_tesseract, gpu_count  # noqa: E402
from .resources import container_cpu_args, container_memory_args  # noqa: E402

logger = logging.getLogger(__name__)

_tl = threading.local()  # thread-local state (image_tag, gpu_id, last_apply_error)


@dataclass(frozen=True)
class WorkerContext:
    """Per-thread context set by :func:`run_with_gpu_pool`.

    Suites can read this inside their work callback (passed to
    ``run_with_gpu_pool``) to discover which GPU they were assigned (the
    device a MemoryPoller samples) and which image tag is serving.

    Both fields are ``None`` outside a runner-managed thread. In serial
    mode ``gpu_id`` is the device :func:`_serial_vram_device` picks, ``None``
    when there is no single one.
    """

    gpu_id: int | str | None
    image_tag: str | None


def current_worker_context() -> WorkerContext:
    """Return the :class:`WorkerContext` for the calling thread.

    Always returns a :class:`WorkerContext`; fields are ``None`` when the
    runner has not set them.
    """
    return WorkerContext(
        gpu_id=getattr(_tl, "gpu_id", None),
        image_tag=getattr(_tl, "image_tag", None),
    )


# Problem name set by run_suite so that run_with_gpu_pool can label containers.
# Docker label scoping prevents concurrent runs on different problems from
# killing each other's containers during cleanup.
_current_problem: str = ""


# ── Container lifecycle tracking ──────────────────────────────────────────────
#
# Tesseract.__exit__ calls .teardown() which docker-removes the container.
# When the process is interrupted (Ctrl-C, SIGTERM, OOM-kill of the Python
# interpreter) the context-manager __exit__ may never fire — especially in
# ThreadPoolExecutor worker threads where KeyboardInterrupt is only delivered
# to the main thread.
#
# We track every container name opened by _tracked_tesseract and remove it from
# the set when the context manager exits normally.  An atexit hook and signal
# handler force-remove any containers still in the set at shutdown.

_live_containers: set[str] = set()
_live_containers_lock = threading.Lock()


def _force_remove_containers() -> None:
    """Force-remove all tracked containers.  Best-effort, never raises."""
    with _live_containers_lock:
        names = list(_live_containers)
        _live_containers.clear()
    for name in names:
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:
            logger.debug("force-remove of container %s failed", name, exc_info=True)


atexit.register(_force_remove_containers)


# In-process Tesseracts (``inprocess:`` tags, used only by the dummy-backed
# framework tests) are cached by API path. ``from_tesseract_api`` builds the
# full FastAPI app + OpenAPI/Pydantic schema on every call (~0.2–1.2 s), which
# dominates those tests since the same dummy module is opened hundreds of times
# (7 solvers × ~120 experiment runs). The resulting instance is stateless and
# fully reusable: ``__enter__`` short-circuits and ``__exit__`` is a no-op when
# there's no serve context, so a single build per path is safe to share.
_inprocess_cache: dict[str, Tesseract] = {}
_inprocess_cache_lock = threading.Lock()


def _inprocess_tesseract(api_path: str) -> Tesseract:
    """Return a cached in-process Tesseract for ``api_path``, building once."""
    with _inprocess_cache_lock:
        t = _inprocess_cache.get(api_path)
        if t is None:
            t = Tesseract.from_tesseract_api(api_path)
            _inprocess_cache[api_path] = t
        return t


@contextlib.contextmanager
def _tracked_tesseract(tag: str, gpus: object, docker_args: object):
    """Open a Tesseract and track its container for cleanup on crash.

    Tags prefixed with ``inprocess:`` use
    :meth:`Tesseract.from_tesseract_api` (no Docker, just imports a
    ``tesseract_api.py``) — meant for end-to-end framework tests
    with the dummy tesseracts in ``tests/dummy_tesseracts/``.
    Every other tag is a Docker image and goes through
    :meth:`Tesseract.from_image`.
    """
    if tag.startswith("inprocess:"):
        # Cached + reused across opens; no container, nothing to tear down.
        yield _inprocess_tesseract(tag[len("inprocess:") :])
        return

    t = Tesseract.from_image(
        tag,
        gpus=gpus,
        docker_args=docker_args,
        num_workers=1,
        timeout=MOSAIC_TESSERACT_TIMEOUT_TUPLE,
    )
    t.__enter__()
    container = t.container_info()
    container_name = container.name
    record_container_thread_env(tag, container.attrs.get("Config", {}).get("Env"))
    if container_name:
        with _live_containers_lock:
            _live_containers.add(container_name)
    try:
        yield t
    finally:
        # restart_container may have replaced the container started here.
        container_name = container_id_from_tesseract(t)
        try:
            t.__exit__(None, None, None)
        finally:
            if container_name:
                with _live_containers_lock:
                    _live_containers.discard(container_name)


# ── Dead containers ───────────────────────────────────────────────────────────
#
# A server that dies mid-request becomes a ``container_died`` failure (see
# harness.classify_failure), and the client learns nothing more about why.
# Docker keeps the stopped container until teardown, together with its exit
# code and logs, so those are read before the container is replaced. Without a
# new container, the later points of a sweep would fail on the closed port
# without running.

_CONTAINER_LOG_TAIL_LINES = 30
# The client can see the connection drop before Docker has recorded the exit.
_CONTAINER_EXIT_WAIT_S = 5.0


def _describe_exit(state: dict) -> str:
    """One line on how a container stopped, from its ``docker inspect`` state."""
    code = state.get("ExitCode")
    text = f"container exited with code {code}"
    # Exit codes above 128 mean the process was killed by signal (code - 128).
    if isinstance(code, int) and code > 128:
        with contextlib.suppress(ValueError):
            text += f" ({signal.Signals(code - 128).name})"
    if state.get("OOMKilled"):
        text += ", killed by Docker for exceeding its memory limit"
    if state.get("Error"):
        text += f"; Docker reported: {state['Error']}"
    return text


def container_death_report(t: Tesseract) -> dict[str, str] | None:
    """Return how ``t``'s container stopped and the last lines it logged.

    The keys are ``container_exit`` and ``container_log``. Returns ``None``
    for a Tesseract with no container (``inprocess:`` tags).
    """
    try:
        container = t.container_info()
    except (RuntimeError, AttributeError):
        return None
    try:
        container.wait(timeout=_CONTAINER_EXIT_WAIT_S)
    except TimeoutError:
        container_exit = (
            f"container still running {_CONTAINER_EXIT_WAIT_S:.0f} s "
            "after the connection dropped"
        )
    else:
        container.reload()
        container_exit = _describe_exit(container.attrs.get("State", {}))
    log_tail = t.server_logs().splitlines()[-_CONTAINER_LOG_TAIL_LINES:]
    return {"container_exit": container_exit, "container_log": "\n".join(log_tail)}


def restart_container(t: Tesseract) -> None:
    """Serve ``t`` in a new container with the same image, GPUs and Docker args."""
    old_name = t.container_info().name
    t.teardown()
    with _live_containers_lock:
        _live_containers.discard(old_name)
    t.serve()
    new_name = t.container_info().name
    with _live_containers_lock:
        _live_containers.add(new_name)


# ── Docker setup diagnostics ──────────────────────────────────────────────────
#
# A container-launch failure surfaces as whatever tesseract_core raised, and
# that text is a Docker stderr dump: it says what went wrong at the daemon but
# nothing about what the user should do next. Worse, one of the three common
# causes is mislabelled at the source — when the daemon is unreachable,
# ``Images.get`` sees ``docker inspect`` fail, cannot tell "no daemon" from "no
# such image", and raises ``ImageNotFound``. The runner then tells you to
# rebuild an image that is already there. So we probe the daemon rather than
# trust the exception type.
#
# The raw error keeps its per-solver line: it is the part that varies, and no
# detail that used to be visible is lost. The hint does not go there. One bad
# host setup fails every solver in the pool at the same instant, so a per-solver
# hint would repeat the same paragraph once per solver and bury the one line
# that differs. Instead each distinct hint is collected and printed once at the
# end of the run, naming the solvers it covers — which also makes it obvious
# when one solver failed for a *different* reason than the rest.

_DOCKER_PROBE_TIMEOUT = 5.0

# Substrings Docker/NVIDIA emit when a GPU was requested and no container
# runtime can provide one. Matched case-insensitively.
_GPU_RUNTIME_MARKERS = (
    "failed to discover gpu vendor",
    "no known gpu vendor",
    "could not select device driver",
    "nvidia-container-cli",
    "nvidia-container-runtime",
)

_MISSING_IMAGE_MARKERS = (
    "not found",
    "no such image",
    "repository does not exist",
    "pull access denied",
    # tesseract_core's exception class name, matched so the classification
    # survives a reworded message upstream.
    "imagenotfound",
)


def _probe_docker_daemon() -> bool:
    """Shell out to ``docker info``. Best-effort; False on any failure."""
    try:
        return (
            subprocess.run(
                ["docker", "info"],
                capture_output=True,
                check=False,
                timeout=_DOCKER_PROBE_TIMEOUT,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        # No docker binary on PATH, or the probe itself timed out. Either way
        # we cannot reach a daemon, which is exactly what the caller asked.
        return False


_daemon_reachable: bool | None = None
_daemon_probe_lock = threading.Lock()


def _docker_daemon_reachable() -> bool:
    """True when the Docker daemon answers. Probed once per process.

    The GPU pool fails every solver at the same instant when the daemon is
    down, so probing per failure would bolt one subprocess — up to
    ``_DOCKER_PROBE_TIMEOUT`` each — onto a run that is already going wrong.
    Daemon availability is effectively constant across a benchmark run, and a
    stale answer costs at worst a less precise hint, never a wrong result.
    """
    global _daemon_reachable
    with _daemon_probe_lock:
        if _daemon_reachable is None:
            _daemon_reachable = _probe_docker_daemon()
        return _daemon_reachable


def _docker_setup_hint(exc: BaseException) -> str | None:
    """Actionable one-liner for a common Docker setup failure, else None.

    Returning None means "we don't recognise this", and the caller falls back
    to printing the raw error alone. Guessing wrong is worse than not guessing.
    """
    text = f"{type(exc).__name__}: {exc}".lower()

    if any(marker in text for marker in _GPU_RUNTIME_MARKERS):
        return (
            "no NVIDIA container runtime on this host, so a GPU container cannot "
            "start. Re-run with `--gpus none` to skip GPU usage (or `--hardware "
            "cpu` to filter to CPU solvers), or install the NVIDIA Container "
            "Toolkit."
        )

    looks_like_missing_image = any(m in text for m in _MISSING_IMAGE_MARKERS)

    # Probed before the image verdict, because a dead daemon arrives here
    # wearing an ImageNotFound label and no amount of rebuilding will fix it.
    if not _docker_daemon_reachable():
        return "the Docker daemon is not reachable — is Docker running?"

    if looks_like_missing_image:
        return (
            "the solver image is missing. Run `mosaic run` without `--no-build` "
            "to build it first."
        )
    return None


_pending_hints: dict[str, list[str]] = {}
_hint_lock = threading.Lock()


def _warn_docker_failure(prefix: str, exc: BaseException, solver: str) -> None:
    """Warn about *exc* and stash any setup hint for the end-of-run summary.

    *prefix* carries its own separator so each call site keeps the wording it
    already had. *solver* names the failure for the hint summary; it is not
    used in the warning line, which the caller has already worded.
    """
    print_warn(f"{prefix}{exc}")
    hint = _docker_setup_hint(exc)
    if hint is None:
        return
    with _hint_lock:
        _pending_hints.setdefault(hint, []).append(solver)


def flush_docker_hints() -> None:
    """Print each collected setup hint once, naming the solvers it covers.

    Called at the end of a build or a solver pool. A no-op when nothing
    recognisable failed, so callers can invoke it unconditionally. Draining
    the accumulator keeps a later pool in the same process from re-reporting
    hints an earlier one already showed.
    """
    with _hint_lock:
        pending = dict(_pending_hints)
        _pending_hints.clear()
    if not pending:
        return
    console.print()
    for hint, solvers in pending.items():
        print_hint(f"{', '.join(sorted(set(solvers)))}: {hint}")


# ── Image management ──────────────────────────────────────────────────────────


def build_all(
    cfg: Problem, tag: str = "latest", max_workers: int = 2
) -> dict[str, str]:
    """Build all solver images in parallel. Returns name → image_tag.

    Shells out to the ``tesseract build`` CLI for each solver and lets
    BuildKit's layer cache decide what to actually re-execute — fully cached
    builds return in seconds, source-changed solvers rebuild only the affected
    layers. Per-problem failures are isolated by the caller in ``cli.build``.

    max_workers limits concurrent Docker builds to avoid overloading the host
    when multiple benchmark runs execute simultaneously.
    """
    import yaml

    def _resolve_tag(name: str, spec: object) -> str:
        """Derive the expected image tag for a solver without building."""
        if spec.image_tag:
            return spec.image_tag
        config_path = cfg.tesseract_dir / spec.dir / "tesseract_config.yaml"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                tconfig = yaml.safe_load(f)
            image_name = tconfig.get("name", spec.dir)
            return f"{image_name}:{tag}"
        return f"{spec.dir}:{tag}"

    def _build(spec: object) -> tuple[str, str]:
        name = spec.name  # type: ignore[attr-defined]
        tesseract_path = cfg.tesseract_dir / spec.dir
        t0 = time.monotonic()
        # A bare `tesseract` on PATH can be Tesseract OCR.
        cli = [sys.executable, "-m", "tesseract_core.sdk.cli"]
        r = subprocess.run(
            [*cli, "build", "--tag", tag, str(tesseract_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.monotonic() - t0
        if r.returncode != 0:
            raise RuntimeError(
                f"{name}: tesseract build failed (exit {r.returncode}):\n"
                f"stdout: {r.stdout[-2000:]}\nstderr: {r.stderr[-2000:]}"
            )
        # tesseract build prints the built images as a JSON array on stdout —
        # take the last non-empty line so any leading log noise is ignored.
        last_line = next(
            (ln for ln in reversed(r.stdout.splitlines()) if ln.strip()), ""
        )
        try:
            built_tags = json.loads(last_line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{name}: could not parse tesseract build output: {last_line!r}"
            ) from exc
        # tesseract build always tags the image with both ``:latest`` and
        # ``:<version>``; their order in the JSON output isn't guaranteed,
        # so prefer ``:latest`` deterministically rather than picking
        # ``built_tags[0]`` (which made some solvers log a version-pinned
        # tag while others showed ``:latest``).
        image_tag = next(
            (t for t in built_tags if t.endswith(":latest")),
            built_tags[0],
        )
        console.print(
            f"  [cyan]{name:<16}[/cyan] → {image_tag}  [dim]({elapsed:.1f}s)[/dim]"
        )
        return name, image_tag

    images: dict[str, str] = {}
    failed: list[str] = []
    with make_build_progress() as progress:
        task = progress.add_task("building solver images...", total=len(cfg.solvers))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_build, spec): spec.name for spec in cfg.solvers}
            for future in concurrent.futures.as_completed(futures):
                solver_name = futures[future]
                try:
                    name, img_tag = future.result()
                    images[name] = img_tag
                except Exception as exc:
                    failed.append(solver_name)
                    _warn_docker_failure(
                        f"BUILD FAILED: {solver_name} — ", exc, solver_name
                    )
                progress.advance(task)
    if failed:
        console.print(
            f"\n[bold yellow]⚠ {len(failed)} solver(s) failed to build and will "
            f"be skipped: {', '.join(sorted(failed))}[/bold yellow]\n"
        )
    flush_docker_hints()
    return images


def image_tags_no_build(cfg: Problem) -> dict[str, str]:
    """Return name → image_tag without building.

    Uses ``SolverSpec.image_tag`` if set, otherwise derives the image name
    from the ``tesseract_config.yaml``.
    """
    import yaml

    tags = {}
    for spec in cfg.solvers:
        name = spec.name
        if spec.image_tag:
            tags[name] = spec.image_tag
        else:
            config_path = cfg.tesseract_dir / spec.dir / "tesseract_config.yaml"
            if config_path.exists():
                with open(config_path, encoding="utf-8") as f:
                    tconfig = yaml.safe_load(f)
                image_name = tconfig.get("name", spec.dir)
                tags[name] = f"{image_name}:latest"
            else:
                tags[name] = f"{spec.dir}:latest"

    registry = os.environ.get("MOSAIC_IMAGE_REGISTRY", "")
    if registry:
        registry = registry.rstrip("/")
        tags = {name: f"{registry}/{tag}" for name, tag in tags.items()}

    return tags


# ── Suite orchestration ───────────────────────────────────────────────────────


def _experiment_already_complete(suite_dir: object, name: str) -> bool:
    """True if a prior run wrote artifacts for *name* under *suite_dir*.

    Matches two on-disk layouts:
      1. ``<suite_dir>/<name>/result.json`` — most experiments.
      2. ``<suite_dir>/<name>/*/result.json`` — multi-IC experiments
         (forward.agreement with several ICs). Considered complete when at
         least one IC subdir has a ``result.json`` and every subdir has one.

    Note that this is a coarse signal: a partially-completed multi-IC
    experiment that didn't get to write any ICs is not detected and will
    re-run from scratch under ``--continue``.
    """
    exp_dir = suite_dir / name
    if not exp_dir.is_dir():
        return False
    if (exp_dir / "result.json").exists():
        return True
    subdirs = [p for p in exp_dir.iterdir() if p.is_dir()]
    return bool(subdirs and all((p / "result.json").exists() for p in subdirs))


def _has_cells_to_rerun(exp_key: str) -> bool:
    """Whether an active ``--only`` filter selects a cell of *exp_key*."""
    from .cell_filter import get_active

    active = get_active()
    return bool(active) and any(key == exp_key for key, _ in active)


def plot_keys(names: list[str], plot_fns: dict) -> list[str]:
    """The ``plot_fns`` keys that draw *names*, in order and each once.

    An experiment that fans out (``agreement`` with one run per IC) runs as
    ``agreement/tgv``, ``agreement/multimode``, …, but its plot is registered
    under ``agreement``, so a name falls back to its closest registered
    parent. A name with no plot of its own or of a parent is kept as is.
    """
    keys: list[str] = []
    for name in names:
        key = name
        while key not in plot_fns and "/" in key:
            key = key.rpartition("/")[0]
        if key not in plot_fns:
            key = name
        if key not in keys:
            keys.append(key)
    return keys


def run_suite(
    cfg: Problem,
    tags: dict[str, str],
    experiments: dict,
    to_run: list[str] | None = None,
    plots: bool = True,
    plot_fns: dict | None = None,
    suite_name: str = "",
    verbose_errors: bool = False,
    overrides: dict | None = None,
    skip_completed: bool = False,
) -> dict[str, dict]:
    """Run a set of named experiments and optionally generate plots.

    Args:
        cfg:             Problem instance.
        tags:            solver name → image tag mapping.
        experiments:     {name: callable(cfg, tags) → dict}
        to_run:          subset of names to run; None runs all.
        plots:           if True, call matching entries in plot_fns after experiments.
        plot_fns:        {name: callable(cfg)} for plot generation; None skips
                         plots. Entries whose name starts with ``"_extra/"`` are
                         suite-wide bonus plots — fired unconditionally after the
                         per-experiment plots, regardless of which experiments ran.
        suite_name:      name of the suite (e.g. "forward"), passed for display.
        verbose_errors:  if True, print full traceback on experiment/plot failures.
        overrides:       extra keyword arguments forwarded to each experiment callable.
        skip_completed:  if True, experiments whose result.json already exists
                         on disk are skipped (drives ``mosaic run --continue``).

    Returns:
        {experiment_name: results_dict}
    """
    from .io import results_dir

    global _current_problem
    _current_problem = (
        cfg.name
    )  # label containers so cleanup only kills this problem's containers
    to_run = to_run or list(experiments)
    suffix = "_debug" if (overrides or {}).get("debug") else ""
    suite_dir = results_dir() / cfg.name / suite_name
    n_experiments = len(to_run)
    n_solvers = len(cfg.solvers)
    console.print(
        f"  [dim]{n_experiments} experiment(s) queued, {n_solvers} solver(s) registered[/dim]"
    )
    results: dict[str, dict] = {}
    for ei, name in enumerate(to_run, 1):
        if name not in experiments:
            available = sorted(experiments.keys())
            print_warn(
                f"unknown experiment {name!r}. Available for this suite: {available}"
            )
            continue
        print_rule(f"experiment: {name} [{ei}/{n_experiments}]")
        if (
            skip_completed
            and _experiment_already_complete(suite_dir, f"{name}{suffix}")
            and not _has_cells_to_rerun(f"{suite_name}/{name}")
        ):
            print_skip(f"{name}: existing results found — re-use under --continue")
            results[name] = {"status": "skipped_continue"}
            continue
        try:
            results[name] = experiments[name](cfg, tags, **(overrides or {}))
        except NotImplementedError as exc:
            print_skip(str(exc))
        except Exception as exc:
            if verbose_errors:
                console.print_exception()
            print_warn(f"{name} failed: {exc}")
        finally:
            # Drop JAX's compiled-program cache between experiments to bound
            # process memory. Heavy optim runs (e.g. L-BFGS) can otherwise
            # leak enough XLA staging memory to make all later JIT compiles
            # fail with ``Cannot allocate memory``.
            try:
                import jax

                jax.clear_caches()
            except Exception:
                logger.debug("jax.clear_caches() failed", exc_info=True)

    if plots and plot_fns:
        print_rule("plots")
        # Use the full (unfiltered) config for plot generation so all solvers
        # appear in plots even when this run targeted only a subset via --solvers.
        try:
            from mosaic.benchmarks.problems import get_config as _get_cfg

            _plot_cfg = _get_cfg(cfg.name)
        except Exception:
            _plot_cfg = cfg
        # Regular per-experiment plots: only fire when the matching experiment ran.
        for name in plot_keys([n for n in to_run if n in results], plot_fns):
            if name in plot_fns:
                try:
                    plot_fns[name](_plot_cfg, suffix=suffix)
                except Exception as exc:
                    if verbose_errors:
                        console.print_exception()
                    print_warn(f"plot_{name} failed: {exc}")
        # Suite-wide bonus plots ("_extra/<name>") — fire unconditionally.
        for key, fn in plot_fns.items():
            if not key.startswith("_extra/"):
                continue
            short_name = key[len("_extra/") :]
            try:
                fn(_plot_cfg)
            except Exception as exc:
                if verbose_errors:
                    console.print_exception()
                print_warn(f"{short_name} failed: {exc}")

    return results


# ── Per-solver loop ───────────────────────────────────────────────────────────


def per_solver_loop(
    cfg: Problem,
    tags: dict[str, str],
    solver_names: list[str],
    work_one: Callable,
    *,
    gpu_ids: list[str] | None = None,
    print_done: bool = True,
    catch: bool = False,
    catch_label: str = "work failed",
    on_error: Callable[[str, Exception], None] | None = None,
) -> dict[str, float]:
    """Run ``work_one(name, t)`` for each solver, returning ``{name: wall_seconds}``.

    Centralises the per-solver bookkeeping that every harness used to repeat
    inline:

      * ``t0 = time.perf_counter()`` start / ``elapsed = ... - t0`` end
      * Records ``elapsed`` in the returned ``wall_times`` dict
      * Optionally prints ``  {color}{name}[/] done in {elapsed:.1f}s`` after
        each solver completes (``print_done=True``, default)
      * Optionally swallows worker exceptions and prints a one-line SKIP marker
        in the solver's color (``catch=True`` — used by gradient harnesses
        that want one failing solver to not abort the others)

    The framework runs solver workers either serially (one Tesseract at a time)
    or in parallel across a GPU pool — see :func:`run_with_gpu_pool`. This
    helper sits on top of that loop and adds nothing more than the
    bookkeeping common to every existing harness.
    """
    wall_times: dict[str, float] = {}

    def _wrapper(name: str, t: object) -> None:
        color = cfg.solver(name).color
        t0 = time.perf_counter()
        try:
            work_one(name, t)
        except Exception as exc:
            if not catch:
                raise
            console.print(
                f"  [{color}]{name}[/] [yellow]SKIP ({catch_label}: {exc})[/]"
            )
            if on_error is not None:
                on_error(name, exc)
            return
        elapsed = time.perf_counter() - t0
        wall_times[name] = elapsed
        if print_done:
            console.print(f"  [{color}]{name}[/] done in {elapsed:.1f}s")

    run_with_gpu_pool(solver_names, tags, _wrapper, gpu_ids=gpu_ids, on_error=on_error)
    return wall_times


# ── Parameter sweeps ─────────────────────────────────────────────────────────


def solver_sweep(
    cfg: Problem,
    tags: dict[str, str],
    conditions: list,
    fn: Callable,
    *,
    suite: str = "forward",
    experiment: str | None = None,
    label_fn: Callable | None = None,
    key_fn: Callable | None = None,
    auto_status: bool = True,
    gpu_ids: list[str] | None = None,
) -> dict[str, dict]:
    """Open one Tesseract per solver; call fn(name, t, cond) for each condition.

    fn(name, t, cond) → result
        Return None to signal failure.

    suite          suite name used to filter excluded solvers (default "forward").
    experiment     experiment name (optional) used for most-specific exclusion
                   key matching — e.g. ``suite="forward", experiment="agreement"``
                   will honour a ``"forward/agreement"`` exclusion entry.
    label_fn(cond) → str      progress label for the condition; default str(cond)
    key_fn(cond)   → hashable result dict key extracted from cond; default identity
    auto_status    if True (default), prints "  {label}  ok/FAIL" after each call
                   based on whether the result is None. Set False when fn handles
                   its own per-condition output (e.g. chunk-level progress).
    gpu_ids        if given, run each solver container in parallel, each pinned to
                   a GPU from the list (wraps round-robin if #solvers > #GPUs).

    Returns: ({solver_name: {key: result}}, {solver_name: wall_seconds})
    """
    from .utils import active_solvers

    conditions = list(conditions)
    names = active_solvers(cfg, suite, experiment)
    raw: dict[str, dict] = {name: {} for name in names}
    wall_times: dict[str, float] = {}

    n_solvers = len(names)
    n_conds = len(conditions)
    n_total = n_solvers * n_conds

    if n_total == 0:
        return raw, wall_times

    # Print sweep header so users know the grid size before work begins.
    cond_labels = [label_fn(c) if label_fn else str(c) for c in conditions]
    console.print(
        f"  [dim]sweep: {n_solvers} solver(s) x {n_conds} condition(s)"
        f" = {n_total} calls[/dim]"
    )
    console.print(f"  [dim]solvers: {', '.join(names)}[/dim]")

    # _progress_lock guards the Rich Progress bar advance() calls and the
    # completed-call counter in the multi-GPU parallel path where _per_solver
    # runs on multiple threads.
    _progress_lock = threading.Lock()
    _calls_done = 0

    with make_sweep_progress(total=n_total) as progress:
        task = progress.add_task("running sweep...", total=n_total)

        def _per_solver(name: str, t: object) -> None:
            nonlocal _calls_done
            si = names.index(name) + 1
            color = cfg.solver(name).color
            console.print(f"  [{color}]{name}[/] [dim]solver {si}/{n_solvers}[/dim]")
            t0 = time.perf_counter()
            for ci, cond in enumerate(conditions, 1):
                label = cond_labels[ci - 1]
                key = key_fn(cond) if key_fn else cond
                tc = time.perf_counter()
                result = fn(name, t, cond)
                dt = time.perf_counter() - tc
                raw[name][key] = result
                with _progress_lock:
                    _calls_done += 1
                    done = _calls_done
                if auto_status:
                    step = f"[dim]step {ci}/{n_conds}  [{done}/{n_total} total][/dim]"
                    if result is None:
                        console.print(
                            f"  [{color}]{name:<16}[/] {label:<12} [red]FAIL[/] ({dt:.1f}s)"
                            f"  {step}"
                        )
                    else:
                        console.print(
                            f"  [{color}]{name:<16}[/] {label:<12} [green]ok[/]   ({dt:.1f}s)"
                            f"  {step}"
                        )
                with _progress_lock:
                    progress.advance(task)
            elapsed = time.perf_counter() - t0
            wall_times[name] = elapsed
            console.print(f"  [{color}]{name}[/] done in {elapsed:.1f}s")

        run_with_gpu_pool(names, tags, _per_solver, gpu_ids=gpu_ids)
    return raw, wall_times


# ── GPU pool dispatch ─────────────────────────────────────────────────────────


@functools.cache
def _serial_vram_device() -> int | None:
    """The GPU whose memory a serial run samples, when no ``--gpus`` pins one.

    Serial containers see every GPU. With exactly one visible, that is the
    device the solver uses. With several, a solver may use any of them, so
    none is sampled and VRAM goes unrecorded; warn once instead.
    """
    n = gpu_count()
    if n == 1:
        return 0
    if n > 1:
        print_warn(
            f"{n} GPUs visible and none chosen: VRAM is not recorded in serial "
            "runs. Pass --gpus to pin each solver to one GPU."
        )
    return None


def run_with_gpu_pool(
    solver_names: list[str],
    tags: dict[str, str],
    fn: Callable,
    gpu_ids: list[str] | None = None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> None:
    """Open one Tesseract per solver and call fn(name, t).

    When gpu_ids is None, runs serially with gpus=["all"] (all GPUs available)
    and records VRAM on the GPU :func:`_serial_vram_device` picks.
    When gpu_ids is [] (empty list), runs serially with gpus=None (CPU-only mode,
    no GPU flags — for --gpus none / CPU-only hosts).
    When gpu_ids is given (non-empty), runs solvers in parallel; each container
    is pinned to a GPU from the pool (wraps round-robin if #solvers > #GPUs).

    Solvers whose image tag is missing from *tags* (e.g. because the build
    failed) are skipped with a warning.

    on_error(name, exc) is invoked when opening the Tesseract container or
    running fn(name, t) raises. Lets callers record the failure so the status
    classifier can mark the solver as FAILED rather than NOT_RUN (which would
    silently hide a broken container).
    """
    # --no-healthcheck prevents Azure's c3-progenitor from killing containers
    # that are mid-computation when the health probe fires (~4 s interval).
    # --label mosaic-problem=<name> scopes cleanup to one problem, preventing
    # concurrent runs from killing each other's containers
    # (use: docker ps -q --filter label=mosaic-problem=<name>).
    _problem_label = _current_problem or "mosaic"
    _NO_HC = ["--no-healthcheck", "--label", f"mosaic-problem={_problem_label}"]
    _NO_HC.extend(container_memory_args())
    _NO_HC.extend(container_cpu_args())

    # Filter out solvers with no built image.
    missing = [n for n in solver_names if n not in tags]
    if missing:
        print_warn(
            f"skipping {len(missing)} solver(s) with no built image: "
            f"{', '.join(missing)}"
        )
    solver_names = [n for n in solver_names if n in tags]

    if gpu_ids is None or gpu_ids == []:
        # gpu_ids=None  → no --gpus flag, use all GPUs (gpus=["all"])
        # gpu_ids=[]    → --gpus none/cpu, CPU-only host (gpus=None, no GPU flags)
        _gpus = None if gpu_ids == [] else ["all"]
        _gpu_id = None if gpu_ids == [] else _serial_vram_device()
        for name in solver_names:
            _tl.image_tag = tags[name]
            _tl.gpu_id = _gpu_id
            try:
                with _tracked_tesseract(tags[name], _gpus, _NO_HC) as t:
                    fn(name, t)
            except Exception as exc:
                _warn_docker_failure(f"{name} failed: ", exc, name)
                if on_error is not None:
                    on_error(name, exc)
        flush_docker_hints()
        return

    # If gpu_ids=[] was handled above (cpu-only), we never reach here.
    # This branch handles actual GPU IDs.
    gpu_q: queue.Queue = queue.Queue()
    for gid in gpu_ids:
        gpu_q.put(gid)

    def _work(name: str) -> None:
        gid = gpu_q.get()
        try:
            _tl.image_tag = tags[name]
            _tl.gpu_id = gid
            with _tracked_tesseract(tags[name], [gid], _NO_HC) as t:
                fn(name, t)
        except Exception as exc:
            _warn_docker_failure(f"{name} failed: ", exc, name)
            if on_error is not None:
                on_error(name, exc)
        finally:
            gpu_q.put(gid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        list(pool.map(_work, solver_names))
    flush_docker_hints()


# ── Solver execution ──────────────────────────────────────────────────────────


def nonfinite_counts(arr: jax.Array) -> str:
    """Summarize the NaN/Inf entries of *arr* for a failure message."""
    n_nan = int(jnp.sum(jnp.isnan(arr)))
    n_inf = int(jnp.sum(jnp.isinf(arr)))
    return f"{n_nan} NaN, {n_inf} Inf of {jnp.size(arr)} values"


def safe_apply(t: Tesseract, inputs: dict, output_key: str) -> jax.Array | None:
    """Forward pass with exception handling and finiteness check.

    Returns the output array on success, ``None`` on any failure (exception
    raised, missing output key, non-finite values).

    **Out-of-band error reporting**: on failure the exception message is
    written to thread-local state and must be retrieved via
    :func:`get_last_apply_error`. The pattern is::

        arr = safe_apply(t, inputs, output_key)
        if arr is None:
            err_msg = get_last_apply_error()  # may be None if cleared
            ...

    Each call overwrites the previous thread's last error; callers that
    interleave multiple ``safe_apply`` invocations should read the error
    immediately after each failure. The same convention applies to
    :func:`safe_apply_with_state`.
    """
    arr, _ = safe_apply_with_state(t, inputs, output_key)
    return arr


def get_last_apply_error() -> str | None:
    """Return the last :func:`safe_apply` failure message for this thread.

    Returns ``None`` if no :func:`safe_apply` / :func:`safe_apply_with_state`
    call has failed on this thread, or if a successful call has overwritten
    the slot.
    """
    return getattr(_tl, "last_apply_error", None)


def _apply_tesseract_with_deadline(t: Tesseract, inputs: dict):
    """Call ``apply_tesseract(t, inputs)``.

    Deadline enforcement is handled by the ``timeout`` parameter passed to
    ``Tesseract.from_image()`` in :func:`run_with_gpu_pool`.
    """
    return apply_tesseract(t, inputs)


def safe_apply_with_state(
    t: Tesseract,
    inputs: dict,
    output_key: str,
    state_keys: list[str] | None = None,
    require_finite: bool = True,
) -> tuple[jax.Array | None, dict[str, jax.Array]]:
    """Forward pass returning (primary array, further output arrays).

    state_keys: output keys to return as arrays alongside the primary one
                (e.g. the pressure and body force of an obstacle run).
    require_finite: treat a non-finite primary array as a failure. Callers
                that score parts of the array on their own (e.g. the frames
                of a trajectory) pass False.

    Returns (None, {}) on failure.
    """
    if state_keys is None:
        state_keys = []
    _tl.last_apply_error = None
    try:
        out = _apply_tesseract_with_deadline(t, inputs)
        if output_key not in out:
            available = sorted(out.keys())
            error_msg = (
                f"output_key {output_key!r} not in solver output. "
                f"Available keys: {available}"
            )
            print_warn(f"apply failed: {error_msg}")
            _tl.last_apply_error = error_msg
            return None, {}
        arr = out[output_key]
        if require_finite and not jnp.all(jnp.isfinite(arr)):
            error_msg = (
                f"solver output {output_key!r} is not finite ({nonfinite_counts(arr)})"
            )
            print_warn(f"apply failed: {error_msg}")
            _tl.last_apply_error = error_msg
            return None, {}
        state = {
            k: jnp.array(out[k]) for k in state_keys if k in out and out[k] is not None
        }
        return arr, state
    except Exception as exc:
        _exc_name = type(exc).__name__
        if isinstance(exc, TimeoutError):
            error_msg = (
                f"{_exc_name}: tesseract did not respond within "
                f"{MOSAIC_TESSERACT_TIMEOUT:.0f}s; {exc}"
            )
        else:
            error_msg = f"{_exc_name}: {exc}"
        print_warn(f"apply failed: {error_msg}")
        _tl.last_apply_error = error_msg
        return None, {}
