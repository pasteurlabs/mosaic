# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path

import pytest


def test_quadrature_on_affine_and_warped_hexes() -> None:
    """A sheared box qualifies for degree two. Warping a single cell forces fallback."""
    pytest.importorskip("firedrake")
    from mosaic_shared.problems.structural_mesh.schemas import make_default_inputs

    api = (
        Path(__file__).resolve().parents[1]
        / "mosaic/tesseracts/structural-mesh/firedrake-structural/tesseract_api.py"
    )
    volume_measure = run_path(str(api))["_volume_measure"]
    mesh = make_default_inputs(nx=2, ny=2, nz=2)["hex_mesh"]
    points = mesh["points"].copy()
    points[:, 0] += 0.25 * points[:, 2]
    assert volume_measure(points, mesh["faces"]).metadata()["quadrature_degree"] == 2

    # Only the last cell touches this corner.
    points[-1, 0] += 0.03125
    assert "quadrature_degree" not in volume_measure(points, mesh["faces"]).metadata()
