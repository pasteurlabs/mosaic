# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""get_solver_image resolves a solver directory to its GHCR reference."""

from __future__ import annotations

import subprocess

import pytest

from mosaic.benchmarks.core import images
from mosaic.benchmarks.core.images import get_solver_image, list_solvers


@pytest.mark.parametrize(
    ("installed", "tag"),
    [("0.4.0", "v0.4.0"), ("0.4.1.dev3+g1234abc", "latest")],
)
def test_default_tag_follows_the_installed_version(monkeypatch, installed, tag):
    monkeypatch.setattr(images, "version", lambda _: installed)
    assert get_solver_image("navier-stokes-grid/exponax", pull=False) == (
        f"ghcr.io/pasteurlabs/mosaic/exponax_navier_stokes_grid:{tag}"
    )


def test_explicit_tag():
    assert get_solver_image("structural-mesh/jax-fem", tag="abc123", pull=False) == (
        "ghcr.io/pasteurlabs/mosaic/jax_fem_structural_mesh:abc123"
    )


def test_lists_solvers_by_domain():
    solvers = list_solvers()
    assert "navier-stokes-grid/exponax" in solvers
    assert "structural-mesh/jax-fem" in solvers


@pytest.mark.parametrize("solver", ["exponax", "no-such-domain/exponax"])
def test_unknown_solver_lists_the_choices(solver):
    with pytest.raises(
        ValueError, match=r"is not a solver.*navier-stokes-grid/exponax"
    ):
        get_solver_image(solver)


@pytest.mark.parametrize(("present", "pulled"), [(True, False), (False, True)])
def test_pulls_only_a_missing_image(monkeypatch, present, pulled):
    calls = []

    def run(cmd, **_):
        calls.append(cmd[:2])
        return subprocess.CompletedProcess(cmd, 0 if present else 1)

    monkeypatch.setattr(images.subprocess, "run", run)
    get_solver_image("navier-stokes-grid/exponax", tag="latest")
    assert (["docker", "pull"] in calls) == pulled
