# Copied from mosaic/mosaic_shared/mpi.py by .github/scripts/vendor-mosaic-shared.py.
# Edit the source, not this copy.
# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a tesseract's solve on several MPI processes.

A served tesseract is a single process. :func:`run` hands a function call to
a pool of MPI processes instead, started with ``mpirun`` on first use and
kept for later calls, so that the setup caches a solver keeps between calls
stay warm. Rank 0 of the pool receives each call from the server over a Unix
socket and broadcasts it, every rank runs the function (SPMD), and rank 0
sends its return value back.

The function must be importable by name from its module, take picklable
arguments and return a picklable result. It runs with ``MPI.COMM_WORLD``
spanning the pool. With one process, :func:`run` calls it in the server
process.

An exception on any rank ends the pool (``MPI_Abort``), since the other ranks
may be waiting in a collective call that will never complete. The server
raises it as a :class:`RuntimeError`, and the next call starts a new pool.

Each solver chooses its number of processes, typically with
:func:`process_count`. The pool's ranks get their share of the CPU budget as
thread counts, see :func:`rank_environment`. Solvers that run as an MPI
program of their own can start it with :func:`mpiexec` and the same
environment.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import importlib
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

# Seconds the pool may take to start MPI, import the solver's module on every
# rank and connect.
_STARTUP_TIMEOUT_S = 300.0
# Seconds between checks of an idle rank for the next call. Blocking MPI calls
# busy-wait in most implementations, so idle ranks poll and sleep instead.
_IDLE_POLL_S = 1e-3
# Lines of the pool's output kept for the error raised when it dies.
_LOG_TAIL_LINES = 30
_SOCKET_ENV = "MOSAIC_MPI_SOCKET"


# ---------------------------------------------------------------------------
# Process count
# ---------------------------------------------------------------------------


def cpu_budget() -> int:
    """Number of CPU cores this tesseract may use.

    ``MOSAIC_CPU_BUDGET`` if set, else the physical cores among the CPUs
    this process may run on (its CPU set, e.g. ``docker run --cpuset-cpus``).
    Hardware threads of one core count once, because MPI ranks busy-wait and
    two of them on the same core slow each other down.
    """
    budget = os.environ.get("MOSAIC_CPU_BUDGET")
    if budget:
        return max(1, int(budget))
    if not hasattr(os, "sched_getaffinity"):  # macOS
        return os.cpu_count() or 1
    cpus = os.sched_getaffinity(0)
    siblings = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            siblings.add(path.read_text().strip())
        except OSError:
            return len(cpus)
    return len(siblings)


def process_count(work: int, min_work_per_process: int) -> int:
    """Processes for a problem of size ``work``, at most :func:`cpu_budget`.

    Each process gets at least ``min_work_per_process`` (in the same unit as
    ``work``, e.g. degrees of freedom), so problems smaller than twice that
    run in one process.
    """
    return max(1, min(cpu_budget(), work // min_work_per_process))


def gather_by_index(
    comm: Any, index: np.ndarray, values: np.ndarray, size: int
) -> np.ndarray:
    """The array of length ``size`` with ``values`` from every process at ``index``.

    Each process passes the entries it owns, e.g. a gradient on its cells in
    input cell order. Every process gets the whole array back.
    """
    out = np.zeros(size, dtype=np.asarray(values).dtype)
    for i, v in zip(comm.allgather(index), comm.allgather(values), strict=True):
        out[i] = v
    return out


def mpiexec(processes: int) -> list[str]:
    """The command prefix that starts a program on ``processes`` MPI processes."""
    # The MPI the Python environment was built with comes first, e.g. a conda
    # environment's, which need not be on PATH.
    search = os.pathsep.join(
        [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
    )
    launcher = shutil.which("mpiexec", path=search) or shutil.which(
        "mpirun", path=search
    )
    if launcher is None:
        raise RuntimeError("Neither mpiexec nor mpirun is on PATH.")
    return [launcher, "-n", str(processes)]


def rank_environment(processes: int) -> dict[str, str]:
    """This process's environment, with thread counts for one of ``processes`` ranks.

    ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and ``DEAL_II_NUM_THREADS``
    are set to the rank's share of :func:`cpu_budget`, unless the environment
    sets them already.
    """
    env = dict(os.environ)
    threads = str(max(1, cpu_budget() // processes))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DEAL_II_NUM_THREADS"):
        env.setdefault(name, threads)
    return env


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


class _Pool:
    """``mpiexec -n processes python -m mosaic_shared.mpi``, connected to rank 0."""

    def __init__(self, processes: int) -> None:
        self.processes = processes
        launcher = mpiexec(processes)

        self._dir = tempfile.mkdtemp(prefix="mosaic-mpi-")
        path = os.path.join(self._dir, "socket")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(path)
        listener.listen(1)

        env = rank_environment(processes)
        env[_SOCKET_ENV] = path
        self._output: collections.deque[str] = collections.deque(maxlen=_LOG_TAIL_LINES)
        self._proc = subprocess.Popen(
            [*launcher, sys.executable, "-m", "mosaic_shared.mpi"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        self._reader = threading.Thread(target=self._forward_output, daemon=True)
        self._reader.start()

        listener.settimeout(1.0)
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        try:
            while True:
                try:
                    sock, _ = listener.accept()
                    break
                except TimeoutError:
                    if self._proc.poll() is not None:
                        raise RuntimeError(self._end_and_report()) from None
                    if time.monotonic() > deadline:
                        self._proc.kill()
                        raise RuntimeError(
                            f"The MPI pool did not connect within "
                            f"{_STARTUP_TIMEOUT_S:.0f} s. {self._end_and_report()}"
                        ) from None
        except BaseException:
            if self._proc.poll() is None:
                self._proc.kill()
                self._end_and_report()
            raise
        finally:
            listener.close()
        sock.settimeout(None)
        self._conn = Connection(sock.detach())

    def _forward_output(self) -> None:
        """Copy the pool's output to the server's stderr, keeping the last lines."""
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            sys.stderr.write(line)
            self._output.append(line)

    def _end_and_report(self) -> str:
        """Wait for the pool to exit, kill it after 10 s, and say how it ended."""
        try:
            code = self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            code = self._proc.wait()
        self._reader.join(timeout=5)
        conn = getattr(self, "_conn", None)
        if conn is not None:
            conn.close()
        errors = [p.read_text() for p in sorted(Path(self._dir).glob("error-*"))]
        shutil.rmtree(self._dir, ignore_errors=True)
        tail = "".join(self._output).rstrip()
        lines = [
            f"The MPI pool of {self.processes} processes exited with code {code}.",
            *errors,
        ]
        if tail:
            lines.append(f"Its last output:\n{tail}")
        return "\n".join(lines)

    def call(self, fn: Callable, args: tuple) -> Any:
        """Run ``fn(*args)`` on every rank and return rank 0's result."""
        module = sys.modules[fn.__module__]
        target = (fn.__module__, getattr(module, "__file__", None), fn.__qualname__)
        try:
            self._conn.send((target, args))
            status, payload = self._conn.recv()
        except (EOFError, OSError):
            raise RuntimeError(self._end_and_report()) from None
        if status == "error":
            self._end_and_report()
            raise RuntimeError(payload)
        return payload

    def close(self) -> None:
        """Ask the ranks to exit, and kill them if they do not."""
        with contextlib.suppress(OSError):
            self._conn.send(None)
        self._end_and_report()


_pool: _Pool | None = None
_pool_lock = threading.Lock()


def run(fn: Callable, *args: Any, processes: int) -> Any:
    """Return ``fn(*args)``, run on ``processes`` MPI processes.

    A running pool with a different number of processes is shut down first.
    """
    global _pool
    with _pool_lock:
        if _pool is not None and _pool.processes != processes:
            _pool.close()
            _pool = None
        if processes <= 1:
            return fn(*args)
        if _pool is None:
            _pool = _Pool(processes)
        try:
            return _pool.call(fn, args)
        except RuntimeError:
            # The pool ends on any error (see the module docstring).
            _pool = None
            raise


@atexit.register
def _close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


# ---------------------------------------------------------------------------
# Rank side
# ---------------------------------------------------------------------------

_modules: dict[str, Any] = {}


def _resolve(module_name: str, path: str | None, qualname: str) -> Callable:
    """The function ``qualname`` of the server's module ``module_name``.

    A tesseract's API module is loaded from its file, under the name the
    server gave it.
    """
    module = _modules.get(module_name)
    if module is None:
        if path is None:
            module = importlib.import_module(module_name)
        else:
            spec = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        _modules[module_name] = module
    obj = module
    for name in qualname.split("."):
        obj = getattr(obj, name)
    return obj


def _serve_calls() -> None:
    """Run the calls the server sends until it sends ``None`` or goes away."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    conn = None
    if comm.rank == 0:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(os.environ[_SOCKET_ENV])
        conn = Connection(sock.detach())

    while True:
        message = None
        if comm.rank == 0:
            try:
                message = conn.recv()
            except EOFError:
                pass
            comm.Ibarrier().Wait()
        else:
            request = comm.Ibarrier()
            while not request.Test():
                time.sleep(_IDLE_POLL_S)
        message = comm.bcast(message, root=0)
        if message is None:
            break
        (module_name, path, qualname), args = message
        try:
            result = _resolve(module_name, path, qualname)(*args)
            if comm.rank == 0:
                conn.send(("ok", result))
        except BaseException as exc:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            error = (
                f"{type(exc).__name__} on MPI rank {comm.rank} of {comm.size}: {exc}"
            )
            # mpirun can drop a rank's last output when it aborts, so the
            # server also reads the error from a file.
            with contextlib.suppress(OSError):
                socket_path = Path(os.environ[_SOCKET_ENV])
                socket_path.with_name(f"error-{comm.rank}").write_text(error)
            if comm.rank == 0:
                with contextlib.suppress(OSError):
                    conn.send(("error", error))
            comm.Abort(1)


if __name__ == "__main__":
    _serve_calls()
