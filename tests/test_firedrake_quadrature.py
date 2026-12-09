# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path

import pytest

from mosaic.mosaic_shared.problems.structural_mesh.schemas import make_default_inputs

_SOLVER_DIR = (
    Path(__file__).resolve().parents[1]
    / "mosaic/tesseracts/structural-mesh/firedrake-structural"
)


def test_quadrature_on_affine_and_warped_hexes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sheared box qualifies for degree two. Warping a single cell forces fallback."""
    pytest.importorskip("firedrake")
    # The solver imports its vendored mosaic_shared copy.
    monkeypatch.syspath_prepend(str(_SOLVER_DIR))
    volume_measure = run_path(str(_SOLVER_DIR / "tesseract_api.py"))["_volume_measure"]
    mesh = make_default_inputs(nx=2, ny=2, nz=2)["hex_mesh"]
    points = mesh["points"].copy()
    points[:, 0] += 0.25 * points[:, 2]
    assert volume_measure(points, mesh["faces"]).metadata()["quadrature_degree"] == 2

    # Only the last cell touches this corner.
    points[-1, 0] += 0.03125
    assert "quadrature_degree" not in volume_measure(points, mesh["faces"]).metadata()
