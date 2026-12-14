# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for mosaic_shared.mpi: the process count and the MPI process pool.

The pool tests need mpi4py and an ``mpiexec`` and are skipped without them.
"""

import importlib.util
import os
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mosaic.mosaic_shared import mpi

# The pool's ranks run ``python -m mosaic_shared.mpi``, and solvers import
# ``mosaic_shared`` too. In a tesseract, the runtime puts the API's directory,
# which holds the vendored copy, on sys.path and PYTHONPATH. Here the test
# functions import the source package from this directory.
_MOSAIC_DIR = Path(__file__).resolve().parents[1] / "mosaic"

# A tesseract's API module is loaded from its file under a name of the
# runtime's choosing, and the pool's ranks have to load it the same way.
_FUNCTIONS = textwrap.dedent(
    """
    import numpy as np
    from mpi4py import MPI

    _calls = 0

    def size_and_rank():
        return MPI.COMM_WORLD.size, MPI.COMM_WORLD.rank

    def rank_sum(x):
        return MPI.COMM_WORLD.allreduce(x * (MPI.COMM_WORLD.rank + 1))

    def calls_so_far():
        global _calls
        _calls += 1
        return _calls

    def gathered_ranks(size):
        from mosaic_shared import mpi

        # Rank r owns the entries r, r + n, r + 2n, ... of the result.
        comm = MPI.COMM_WORLD
        index = np.arange(comm.rank, size, comm.size)
        return mpi.gather_by_index(comm, index, 10.0 * index, size)

    def fail_on(rank):
        if MPI.COMM_WORLD.rank == rank:
            raise ValueError(f"failed on purpose on rank {rank}")
        MPI.COMM_WORLD.barrier()
    """
)


def _has_mpi() -> bool:
    return (
        importlib.util.find_spec("mpi4py") is not None
        and shutil.which("mpiexec") is not None
    )


needs_mpi = pytest.mark.skipif(not _has_mpi(), reason="needs mpi4py and mpiexec")


@pytest.fixture
def functions(tmp_path, monkeypatch):
    """The test functions as a module loaded from a file, like a tesseract API."""
    monkeypatch.syspath_prepend(str(_MOSAIC_DIR))
    pythonpath = [str(_MOSAIC_DIR), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, pythonpath)))
    path = tmp_path / "pool_functions.py"
    path.write_text(_FUNCTIONS)
    spec = importlib.util.spec_from_file_location("pool_functions", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "pool_functions", module)
    spec.loader.exec_module(module)
    yield module
    mpi._close_pool()


@pytest.mark.parametrize(
    ("budget", "work", "expected"),
    [
        ("8", 100, 1),  # under two processes' worth of work
        ("8", 199, 1),
        ("8", 200, 2),
        ("8", 450, 4),
        ("8", 10_000, 8),  # capped by the budget
        ("1", 10_000, 1),
    ],
)
def test_process_count(monkeypatch, budget, work, expected):
    monkeypatch.setenv("MOSAIC_CPU_BUDGET", budget)
    assert mpi.process_count(work, min_work_per_process=100) == expected


def test_cpu_budget_without_env_is_positive(monkeypatch):
    monkeypatch.delenv("MOSAIC_CPU_BUDGET", raising=False)
    assert mpi.cpu_budget() >= 1


def test_rank_environment_shares_the_budget(monkeypatch):
    monkeypatch.setenv("MOSAIC_CPU_BUDGET", "8")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("DEAL_II_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    env = mpi.rank_environment(4)
    assert env["OMP_NUM_THREADS"] == env["DEAL_II_NUM_THREADS"] == "2"
    # Settings of the environment win.
    assert env["OPENBLAS_NUM_THREADS"] == "1"


def test_one_process_runs_here():
    def here(x):
        return x + 1

    # A local function cannot be sent to a pool, so this only passes in-process.
    assert mpi.run(here, 1, processes=1) == 2
    assert mpi._pool is None


@needs_mpi
def test_pool_runs_on_every_rank_and_returns_rank_0(functions):
    assert mpi.run(functions.size_and_rank, processes=2) == (2, 0)
    # Ranks 0 and 1 contribute 1 * 3 and 2 * 3.
    assert mpi.run(functions.rank_sum, 3, processes=2) == 9


@needs_mpi
def test_gather_by_index_collects_every_rank(functions):
    expected = 10.0 * np.arange(7)
    for processes in (1, 3):
        np.testing.assert_array_equal(
            mpi.run(functions.gathered_ranks, 7, processes=processes), expected
        )


@needs_mpi
def test_pool_keeps_state_between_calls(functions):
    assert [mpi.run(functions.calls_so_far, processes=2) for _ in range(3)] == [
        1,
        2,
        3,
    ]


@needs_mpi
def test_pool_restarts_with_a_new_process_count(functions):
    assert mpi.run(functions.size_and_rank, processes=2) == (2, 0)
    assert mpi.run(functions.size_and_rank, processes=3) == (3, 0)
    # One process runs in the server and shuts the pool down.
    assert mpi.run(functions.size_and_rank, processes=1) == (1, 0)
    assert mpi._pool is None


@needs_mpi
def test_error_on_rank_0_is_raised_and_the_next_call_works(functions):
    with pytest.raises(RuntimeError, match="ValueError on MPI rank 0 of 2"):
        mpi.run(functions.fail_on, 0, processes=2)
    assert mpi._pool is None
    assert mpi.run(functions.calls_so_far, processes=2) == 1


@needs_mpi
def test_error_on_another_rank_is_reported(functions):
    with pytest.raises(RuntimeError, match="failed on purpose on rank 1"):
        mpi.run(functions.fail_on, 1, processes=2)
    assert mpi._pool is None
    assert mpi.run(functions.size_and_rank, processes=2) == (2, 0)
