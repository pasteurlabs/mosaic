# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background-polled sampler for GPU VRAM, container RAM and container CPU use.

* :func:`sample_vram_mib` — single-shot NVML query.
* :func:`sample_container_stats` — single-shot Docker-SDK query.
* :func:`container_id_from_tesseract` — pull the container name from a
  served Tesseract handle (via ``container_info()``).
* :class:`MemoryPoller` — context manager that records the **peak**
  observed VRAM and RAM and the mean CPU use over a block of work.

What the numbers mean:

* VRAM is NVML's used memory of the whole device, not of one process. It
  includes the CUDA context and whatever the solver's allocator holds in
  its pools, and anything else running on the same GPU. It excludes the
  memory the driver reserves for itself (768 MiB on an A100 80 GB with
  driver 580), which is what ``nvidia-smi`` shows as "Used".
* RAM is the solver container's memory as ``docker stats`` reports it: the
  cgroup's usage minus its inactive page cache. The harness process is not
  part of it.
* Allocators (XLA, PyTorch, CUDA.jl, Warp) keep their pools between calls,
  and the container serves a whole sweep. Each sweep point's peak is
  therefore at least the pool the points before it left behind. Sweeps run
  in increasing size order, so a recorded peak is the running maximum of the
  true per-point peaks.
* CPU use is the container's CPU time over the polled window divided by its
  wall time, so 1.0 means one core kept busy on average. It counts every
  process and thread in the container, including ones a solver does not
  declare, such as BLAS or OpenMP threads.

Single-shot queries are best-effort (no NVIDIA driver, no Docker socket,
container gone → ``None``) so callers degrade gracefully on CPU-only
hosts.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

# Lazy / optional imports: NVML and Docker may be absent on CI / CPU-only
# hosts. We import inside the helpers so module import never fails — every
# query has its own try/except that returns ``None`` on missing-driver
# errors so callers don't need to feature-detect.

# Module-level cache for the NVML init state. ``nvmlInit()`` is idempotent
# (refcounted), but caching the success/failure avoids retrying on every
# poll when the driver is genuinely unavailable.
_NVML_OK: bool | None = None


def _nvml_ready():
    """Return the ``pynvml`` module if NVML is initialised, else ``None``.

    The upstream package is ``nvidia-ml-py`` (see ``pyproject.toml``); it
    ships a module named ``pynvml`` so the import statement is unchanged.

    Caches the init result so failing hosts (no driver, CPU-only CI) don't
    re-pay the import + init cost on every sample.
    """
    global _NVML_OK
    if _NVML_OK is False:
        return None
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        _NVML_OK = False
        return None
    if _NVML_OK is None:
        try:
            pynvml.nvmlInit()
            _NVML_OK = True
        except Exception:
            _NVML_OK = False
            return None
    return pynvml


def _docker_client():
    """Return a Docker SDK client, or ``None`` if Docker is unreachable.

    The client is constructed once per call (cheap — it's just a wrapper
    around a Unix socket). Returns ``None`` if the SDK can't connect.
    """
    try:
        import docker  # type: ignore[import-not-found]

        return docker.from_env()
    except Exception:
        return None


# ── Single-shot queries ──────────────────────────────────────────────────────


def gpu_count() -> int:
    """Number of NVIDIA GPUs visible via NVML, 0 on any failure."""
    nvml = _nvml_ready()
    if nvml is None:
        return 0
    try:
        return nvml.nvmlDeviceGetCount()
    except Exception:
        return 0


def sample_vram_mib(gpu_id: int | str) -> float | None:
    """Used VRAM on one GPU, in MiB, via NVML.

    Uses the v2 memory query, whose ``used`` leaves out driver-reserved
    memory; the v1 query counts it as used, so a CPU-only solver would read
    several hundred MiB. Drivers without v2 fall back to v1.

    Returns ``None`` on any failure (no NVIDIA driver, invalid ``gpu_id``,
    NVML error) so callers degrade gracefully.
    """
    nvml = _nvml_ready()
    if nvml is None:
        return None
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(int(gpu_id))
        try:
            info = nvml.nvmlDeviceGetMemoryInfo(handle, version=nvml.nvmlMemory_v2)
        except Exception:
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 * 1024)
    except Exception:
        return None


def sample_container_stats(container_id: str) -> tuple[float | None, float | None]:
    """Memory in MiB and cumulative CPU time in seconds of a Docker container.

    Both come from one ``docker stats`` payload via the Docker SDK. Memory is
    computed like ``docker stats``: the cgroup's usage minus its inactive
    page cache (``inactive_file`` on cgroup v2, ``total_inactive_file`` on
    v1). CPU time is ``cpu_stats.cpu_usage.total_usage`` (nanoseconds), the
    CPU time the container has used since it started. ``one_shot`` skips the
    second sample the daemon otherwise waits about a second for to compute
    CPU usage, so rates are left to the caller (see :class:`MemoryPoller`).

    Either value is ``None`` on failure (no Docker socket, container gone,
    missing stats field).
    """
    client = _docker_client()
    if client is None:
        return None, None
    try:
        container = client.containers.get(container_id)
        payload = container.stats(stream=False, one_shot=True)
    except Exception:
        return None, None
    ram = cpu = None
    mem = payload.get("memory_stats", {})
    usage = mem.get("usage")
    if usage is not None:
        stats = mem.get("stats", {})
        inactive = stats.get("inactive_file", stats.get("total_inactive_file", 0))
        if inactive < usage:
            usage -= inactive
        ram = float(usage) / (1024 * 1024)
    total_ns = payload.get("cpu_stats", {}).get("cpu_usage", {}).get("total_usage")
    if total_ns is not None:
        cpu = total_ns / 1e9
    return ram, cpu


def container_id_from_tesseract(t: object) -> str | None:
    """Extract the container name/ID from a served Tesseract handle.

    Uses the ``container_info()`` API (tesseract-core ≥ 1.9.0); returns
    ``None`` when the handle has no Docker container (e.g.
    ``from_tesseract_api`` or ``from_url``).
    """
    try:
        return t.container_info().name  # type: ignore[union-attr]
    except (RuntimeError, AttributeError):
        return None


# ── Polling sampler ──────────────────────────────────────────────────────────


class MemoryPoller:
    """Poll GPU VRAM and container stats in a daemon thread at fixed intervals.

    Records the **peak** observed memory over the lifetime of the context,
    sampling on entry, every ``interval`` seconds, and once more on exit.
    The exit sample covers blocks shorter than ``interval``; since allocator
    pools stay allocated after a call, it sees what the call left resident.
    The container's mean CPU use comes from its CPU time at the first and
    last samples. Sampling is best-effort: any GPU/container that returns
    ``None`` from its query is silently skipped that round, and the
    corresponding key in :attr:`summary` is ``None`` if no sample ever
    succeeded.

    Example::

        with MemoryPoller(gpu_id, container_id) as poller:
            try:
                run_workload()
            except Exception:
                ...  # poller still stops cleanly
        mem = poller.summary
        # {"vram_peak_mib": float | None, "ram_peak_mib": float | None,
        #  "cpu_busy_mean": float | None}

    Args:
        gpu_id: GPU index for NVML (int or str). ``None`` disables VRAM
            sampling.
        container_id: Docker container ID/name. ``None`` disables
            container RAM and CPU sampling.
        interval: Seconds between samples (default 0.5).
    """

    def __init__(
        self,
        gpu_id: int | str | None,
        container_id: str | None,
        interval: float = 0.5,
    ) -> None:
        self._gpu_id = gpu_id
        self._container_id = container_id
        self._interval = interval
        self._stop = threading.Event()
        self._vram: list[float] = []
        self._ram: list[float] = []
        # (monotonic time, container CPU seconds) per successful sample
        self._cpu: list[tuple[float, float]] = []
        self._thread: threading.Thread | None = None

    def __enter__(self) -> Self:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6.0)
        self._sample()

    @property
    def summary(self) -> dict:
        """Peak VRAM and RAM and mean CPU use observed during the context.

        Keys:
            ``vram_peak_mib`` — max VRAM across all samples, or ``None`` if
                ``gpu_id`` was ``None`` or every query failed.
            ``ram_peak_mib``  — max container RAM across all samples, or
                ``None`` if ``container_id`` was ``None`` or every query
                failed.
            ``cpu_busy_mean`` — container CPU seconds between the first and
                last samples divided by the wall time between them, or
                ``None`` with fewer than two samples.
        """
        cpu_busy = None
        if len(self._cpu) > 1:
            (t0, c0), (t1, c1) = self._cpu[0], self._cpu[-1]
            if t1 > t0:
                cpu_busy = (c1 - c0) / (t1 - t0)
        return {
            "vram_peak_mib": max(self._vram) if self._vram else None,
            "ram_peak_mib": max(self._ram) if self._ram else None,
            "cpu_busy_mean": cpu_busy,
        }

    def _sample(self) -> None:
        if self._gpu_id is not None:
            v = sample_vram_mib(self._gpu_id)
            if v is not None:
                self._vram.append(v)
        if self._container_id is not None:
            r, c = sample_container_stats(self._container_id)
            if r is not None:
                self._ram.append(r)
            if c is not None:
                self._cpu.append((time.monotonic(), c))

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)
