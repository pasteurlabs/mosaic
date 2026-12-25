# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mesh, BC, input factory, and diagnostics for structural-mesh."""

from __future__ import annotations

from typing import Any

import numpy as np

from mosaic.benchmarks.core.config import SolverSpec
from mosaic.benchmarks.problems.shared.mesh import hex_mesh_arrays as _hex_mesh_arrays
from mosaic.mosaic_shared.schema_types import (
    HexMesh,
    MeshBC,
    MeshDirichletBC,
    MeshNeumannBC,
)


def _cantilever_bcs(
    points: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    Lx: float = 2.0,
    Ly: float = 1.0,
    Lz: float = 1.0,
    solver_name: str = "jax_fem",
    F_total: float = 1.0,
    corner_load: bool = False,
    corner_y_high: bool = False,
    corner_z_high: bool = False,
    load_axis: str = "z",
    **_: Any,
) -> MeshBC:
    """Cantilever BCs: clamp left face, apply Neumann load on right side.

    Dirichlet: all nodes at x=0, zero displacement (group 1).

    corner_load=False:
      Full right face load in load_axis direction (−z default, or ±y).
      jax_fem   → traction F/(Ly·Lz) in load_axis direction
      topopt_jl → the consistent nodal forces of that traction on the bilinear
                  face elements: F/(ny·nz) at interior nodes, half at edge
                  nodes, a quarter at corner nodes (Neumann groups 1–3)

    corner_load=True:
      One-element patch at a corner of the right face (x=Lx).
      corner_y_high / corner_z_high select which corner (default: y=0, z=0).
      load_axis="z": force ±z (sign based on corner_z_high).
      load_axis="y": force ±y (sign based on corner_y_high).
    """
    n_nodes = len(points)
    tol = 1e-6 * max(Lx, Ly, Lz)

    d_mask = np.zeros(n_nodes, dtype=np.int32)
    d_mask[points[:, 0] < tol] = 1

    n_mask = np.zeros(n_nodes, dtype=np.int32)

    # Solvers that apply Neumann BCs via surface integration in the weak form
    # (FEniCS, Firedrake, FEniCSx, JAX-FEM, feax, deal.II, torch-fem) need traction
    # [force/area].
    # Node-force solvers (TopOpt.jl) get the nodal forces that integration
    # produces on the uniform hex mesh.
    # Solver discovery does not infer this; new solvers must be listed here.
    _traction_solvers = {
        "jax_fem",
        "feax",
        "fenics_structural",
        "dolfinx_structural",
        "firedrake_structural",
        "dealii_structural",
        "torch_fem_structural",
    }
    use_traction = solver_name in _traction_solvers

    if corner_load:
        dy = Ly / ny
        dz = Lz / nz
        y_cond = (
            (points[:, 1] > Ly - dy - tol)
            if corner_y_high
            else (points[:, 1] < dy + tol)
        )
        z_cond = (
            (points[:, 2] > Lz - dz - tol)
            if corner_z_high
            else (points[:, 2] < dz + tol)
        )
        corner = (points[:, 0] > Lx - tol) & y_cond & z_cond
        n_mask[corner] = 1
        n_corner = int(corner.sum())
        force = F_total / (dy * dz) if use_traction else F_total / n_corner
        if load_axis == "y":
            y_sign = -1.0 if corner_y_high else +1.0
            force_vec = np.array([[0.0, y_sign * force, 0.0]], dtype=np.float32)
        else:  # "z"
            z_sign = -1.0 if corner_z_high else +1.0
            force_vec = np.array([[0.0, 0.0, z_sign * force]], dtype=np.float32)
    else:
        right = points[:, 0] > (Lx - tol)
        # +y lateral or −z downward
        direction = np.array([0.0, 1.0, 0.0] if load_axis == "y" else [0.0, 0.0, -1.0])
        if use_traction:
            n_mask[right] = 1
            force_vec = (F_total / (Ly * Lz) * direction)[None].astype(np.float32)
        else:
            # Each face element passes a quarter of its share F/(ny·nz) to each
            # of its four nodes, so a node's force scales with the number of
            # face elements it touches: 4 inside, 2 on an edge, 1 at a corner.
            on_y_edge = (points[:, 1] < tol) | (points[:, 1] > Ly - tol)
            on_z_edge = (points[:, 2] < tol) | (points[:, 2] > Lz - tol)
            n_touching = np.where(on_y_edge, 1, 2) * np.where(on_z_edge, 1, 2)
            for group, touching in enumerate((4, 2, 1), start=1):
                n_mask[right & (n_touching == touching)] = group
            share = F_total / (ny * nz)
            force_vec = (
                share * np.array([1.0, 0.5, 0.25])[:, None] * direction
            ).astype(np.float32)

    return MeshBC(
        dirichlet=MeshDirichletBC(mask=d_mask, values=None),
        neumann=MeshNeumannBC(mask=n_mask, values=force_vec),
    )


# ── Mesh-dim inference helper ─────────────────────────────────────────────────


def _infer_mesh_dims(n_cells: int) -> tuple[int, int, int]:
    """Infer (nx, ny, nz) from a flat cell count for the thin-slab canonical geometry.

    Canonical geometry: ny=2, nz=nx//2 → n_cells = nx * 2 * (nx//2) = nx²
    so nx = round(sqrt(n_cells)).
    """
    nx = round(float(n_cells) ** 0.5)
    ny = 2
    nz = max(1, nx // 2)
    return nx, ny, nz


# ── Input factory ─────────────────────────────────────────────────────────────


def make_inputs(
    spec: SolverSpec,
    ic: np.ndarray,
    *,
    nx: int = 8,
    ny: int | None = None,
    nz: int | None = None,
    N: int | None = None,
    Lx: float = 2.0,
    Ly: float = 1.0,
    Lz: float = 1.0,
    F_total: float = 1.0,
    rho_0: float | None = None,
    corner_load: bool = False,
    corner_y_high: bool = False,
    corner_z_high: bool = False,
    load_axis: str = "z",
    **_: Any,
) -> dict:
    """Build solver input dict from density IC and geometry parameters.

    rho_0, if provided, overrides ic with a uniform density field of that value.
    This allows run_agreement to sweep rho_0 while keeping a fixed IC shape.

    N, if provided, overrides nx (resolution_sweep convention: N = nx).

    When neither N nor explicit nx is given and rho_0 is None, infer nx from
    the IC shape using the canonical thin-slab geometry (ny=2, nz=nx//2).
    This ensures resolution_sweep passes the correct mesh to the solver even
    when the suite does not forward N through the physics kwargs.

    corner_load=True selects a single-element corner patch on the right face
    with an upward (+z) force instead of a full-face downward load.

    jax_fem   expects rho shape (n_cells, 1).
    topopt_jl expects rho shape (n_cells,).
    topopt_jl material params (E, nu, xmin) are injected via SolverSpec.input_overrides.
    """
    if N is not None:
        nx = N
    if ny is None:
        ny = 2
    if nz is None:
        nz = max(1, nx // 2)

    # Infer mesh dims from IC when rho_0 is not specified and IC size disagrees
    # with the default nx×ny×nz.  This makes resolution_sweep work even when the
    # suite does not thread N through the physics kwargs into make_inputs.
    if rho_0 is None and ic is not None and len(ic) != nx * ny * nz:
        nx_inferred, ny_inferred, nz_inferred = _infer_mesh_dims(len(ic))
        # Only accept the inference if the inferred shape exactly matches.
        if nx_inferred * ny_inferred * nz_inferred == len(ic):
            nx, ny, nz = nx_inferred, ny_inferred, nz_inferred

    rho_data = (
        np.full((nx * ny * nz,), float(rho_0), dtype=np.float32)
        if rho_0 is not None
        else ic.astype(np.float32)
    )

    points, cells = _hex_mesh_arrays(nx, ny, nz, Lx, Ly, Lz)
    bc = _cantilever_bcs(
        points,
        nx,
        ny,
        nz,
        Lx,
        Ly,
        Lz,
        # ``_traction_solvers`` keys are slug-form ("jax_fem", "ins_jl"); pass
        # the canonical slug so the traction-vs-node-force dispatch matches.
        solver_name=spec.key,
        F_total=F_total,
        corner_load=corner_load,
        corner_y_high=corner_y_high,
        corner_z_high=corner_z_high,
        load_axis=load_axis,
    )

    hex_mesh = HexMesh(
        points=points.astype(np.float32),
        faces=cells.astype(np.int32),
        n_points=len(points),
        n_faces=len(cells),
    )

    base = {
        "rho": rho_data,
        "hex_mesh": hex_mesh.model_dump(),
        "boundary_conditions": bc.model_dump(),
    }
    return {**base, **spec.input_overrides}


# ── Diagnostics ───────────────────────────────────────────────────────────────


def _get_compliance(compliance: np.ndarray, **_: Any) -> float:
    """Structural compliance C = F^T U (scalar)."""
    return float(compliance)


DIAGNOSTICS = {
    "compliance": _get_compliance,
    # Note: von_mises_stress is also returned by both solvers but computed via
    # different approximations (jax_fem: quadrature-averaged; topopt_jl: centroid
    # B-matrix), giving systematically different magnitudes. Compliance is the
    # primary physically-comparable scalar for the agreement benchmark.
}
