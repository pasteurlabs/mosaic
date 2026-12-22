# Copyright 2026 Jørgen Schartum Dokken
# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Steady SIMP heat conduction on a distributed HEX8 mesh.

One dolfinx-adjoint tape records the Q1 solve and both scalar objectives.
Density and source are independent DG0 controls. The mesh and PETSc setup
follow dolfinx-structural, with one temperature degree of freedom per node.
"""

import hashlib
from typing import Any

import basix.ufl
import dolfinx
import dolfinx.fem.petsc  # registers the PETSc backend used by LinearProblem
import dolfinx_adjoint
import numpy as np
import pyadjoint
import ufl
from mosaic_shared import mpi
from mosaic_shared.problems.thermal_mesh import (
    InputSchema as _CanonicalInputSchema,
)
from mosaic_shared.problems.thermal_mesh import (
    OutputSchema as _CanonicalOutputSchema,
)
from mosaic_shared.problems.thermal_mesh import check_steady
from mosaic_shared.schema_types import make_differentiable
from mpi4py import MPI
from pydantic import Field, model_validator
from tesseract_core.runtime import ShapeDType


class InputSchema(make_differentiable(_CanonicalInputSchema, ["rho", "source"])):
    """Thermal inputs with SIMP material parameters."""

    k_max: float = Field(default=1.0, description="Fully solid thermal conductivity.")
    p_exp: float = Field(default=3.0, description="SIMP penalisation exponent.")

    @model_validator(mode="after")
    def _check_steady(self) -> "InputSchema":
        check_steady(self, "FEniCSx")
        return self


class OutputSchema(
    make_differentiable(
        _CanonicalOutputSchema, ["thermal_compliance", "identification_error"]
    )
):
    """Heat flux work and squared nodal temperature misfit."""


# The scalar diffusion operator needs no rigid-body modes. Use the same
# preconditioner for both solves and resolve changes below float32 precision.
_PETSC_OPTIONS = {
    "ksp_type": "cg",
    "ksp_rtol": 1e-10,
    "pc_type": "gamg",
    "mg_levels_ksp_type": "richardson",
    "mg_levels_pc_type": "sor",
    "ksp_error_if_not_converged": True,
}


def _root_only(comm: MPI.Comm, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """The arrays on rank 0, empty arrays of the same row shape elsewhere.

    Every process receives the full (replicated) inputs; DOLFINx expects each
    input entity on one process only and distributes it from there.
    """
    if comm.rank == 0:
        return arrays
    return tuple(np.empty((0, *a.shape[1:]), dtype=a.dtype) for a in arrays)


def _build_mesh(
    pts: np.ndarray, cells: np.ndarray, comm: MPI.Comm
) -> dolfinx.mesh.Mesh:
    """Create a (distributed) DOLFINx hexahedral mesh from the input arrays.

    Args:
        pts: Node coordinates, shape (n_nodes, 3), on rank 0 (empty elsewhere).
        cells: HEX8 connectivity in VTK / Abaqus order, shape (n_cells, 8), on
            rank 0 (empty elsewhere).
        comm: Communicator to distribute the mesh over.

    Returns:
        DOLFINx mesh. ``topology.original_cell_index`` and
        ``geometry.input_global_indices`` map its cells and nodes back to the
        input arrays.
    """
    perm = dolfinx.cpp.io.perm_vtk(dolfinx.mesh.CellType.hexahedron, 8)
    coord_el = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
    return dolfinx.mesh.create_mesh(
        comm,
        np.ascontiguousarray(cells[:, perm], dtype=np.int64),
        coord_el,
        np.ascontiguousarray(pts, dtype=np.float64),
    )


def _estimate_quadrature_degree_of_geometry(
    pts: np.ndarray, cells: np.ndarray, comm: MPI.Comm
) -> int | None:
    """Exact quadrature degree for the Q1 stiffness form, if the geometry allows one.

    UFL estimates the quadrature degree as if every hexahedron were a general
    trilinear map, adding 3 for det(J). On a parallelepiped J is constant, so
    the Q1 stiffness integrand with a cellwise-constant conductivity has degree <= 2 in
    each reference direction and degree 2 (2 Gauss points per direction)
    integrates it exactly. Forms dolfinx-adjoint derives from ``a`` (adjoint,
    derivative w.r.t. rho) inherit the measure's metadata.

    The result is reduced over ``comm``, so every process uses the same
    quadrature rule (and compiles the same kernels) even when each holds only
    part of the cells.

    Args:
        pts: Node coordinates, shape (n_nodes, 3).
        cells: HEX8 connectivity in VTK / Abaqus order, shape (n_cells, 8).
        comm: Communicator of the mesh.

    Returns:
        2 if all cells on all processes are parallelepipeds, else None (keep
        UFL's estimate).
    """
    x = pts[cells]  # (n_cells, 8, 3)
    x0, x1, x3, x4 = x[:, 0], x[:, 1], x[:, 3], x[:, 4]
    # Vertices 2, 5, 7, 6 of a parallelepiped, from vertex 0 and its 3 edges.
    expected = np.stack(
        [x1 + x3 - x0, x1 + x4 - x0, x3 + x4 - x0, x1 + x3 + x4 - 2.0 * x0], axis=1
    )
    extent = comm.allreduce(float(np.ptp(pts)) if len(pts) else 0.0, op=MPI.MAX)
    affine = bool(
        np.allclose(x[:, [2, 5, 7, 6]], expected, rtol=0.0, atol=1e-10 * extent)
    )
    return 2 if comm.allreduce(affine, op=MPI.LAND) else None


def _boundary_tags(
    msh: dolfinx.mesh.Mesh, dmask: np.ndarray, nmask: np.ndarray
) -> tuple[dolfinx.mesh.MeshTags, dolfinx.mesh.MeshTags]:
    """Mark exterior facets whose four input nodes all have the same group."""
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)
    msh.topology.create_connectivity(fdim, 0)
    facets = dolfinx.mesh.exterior_facet_indices(msh.topology)
    geometry = dolfinx.mesh.entities_to_geometry(msh, fdim, facets)
    nodes = msh.geometry.input_global_indices[geometry]

    def tags(mask: np.ndarray) -> dolfinx.mesh.MeshTags:
        groups = mask[nodes]
        keep = (groups[:, 0] > 0) & np.all(groups == groups[:, :1], axis=1)
        return dolfinx.mesh.meshtags(msh, fdim, facets[keep], groups[keep, 0])

    return tags(dmask), tags(nmask)


def _nodal_misfit(T: dolfinx.fem.Function, target: np.ndarray) -> ufl.Form:
    """Express the unweighted sum over supplied target nodes in UFL.

    The vertex rule gives each node a weight from every incident cell.
    Assemble those weights with the same rule and divide them out at the
    vertices. Shared nodes must include contributions from every rank.
    """
    V = T.function_space
    msh = V.mesh
    dx_v = ufl.Measure(
        "dx", domain=msh, metadata={"quadrature_rule": "vertex", "quadrature_degree": 1}
    )
    weights = dolfinx.fem.assemble_vector(dolfinx.fem.form(ufl.TestFunction(V) * dx_v))
    weights.scatter_reverse(dolfinx.la.InsertMode.add)
    weights.scatter_forward()
    mass = dolfinx.fem.Function(V)
    mass.x.array[:] = weights.array

    # Geometry and scalar Q1 have the same cell-local vertex order, but
    # their process-local numbering can differ. Include ghost dofs too.
    target_fn = dolfinx.fem.Function(V)
    mask = dolfinx.fem.Function(V)
    nodes = np.empty(len(target_fn.x.array), dtype=np.int64)
    nodes[V.dofmap.list] = msh.geometry.input_global_indices[msh.geometry.dofmaps[0]]
    supplied = nodes < len(target)
    target_fn.x.array[supplied] = target[nodes[supplied]]
    mask.x.array[:] = supplied
    return (T - target_fn) ** 2 * mask / mass * dx_v


# Cache a single tape, including its linear solvers. Both endpoints replay
# it at their own controls, even for an apply and VJP at the same point.
_SETUP_CACHE: dict[str, dict[str, Any]] = {}


def _build_reduced_functionals(
    pts: np.ndarray,
    cells: np.ndarray,
    dmask: np.ndarray,
    dvalues: np.ndarray,
    nmask: np.ndarray,
    nvalues: np.ndarray,
    target: np.ndarray,
    k_max: float,
    p_exp: float,
) -> dict[str, Any]:
    """Record the solve and two functionals of the same temperature field."""
    comm = MPI.COMM_WORLD
    pts0, cells0 = _root_only(comm, pts, cells)
    msh = _build_mesh(pts0, cells0, comm)
    V = dolfinx.fem.functionspace(msh, ("Lagrange", 1))
    Q = dolfinx.fem.functionspace(msh, ("DG", 0))
    n_owned = msh.topology.index_map(msh.topology.dim).size_local

    dtags, ntags = _boundary_tags(msh, dmask, nmask)
    if not comm.allreduce(len(dtags.indices), op=MPI.SUM):
        raise ValueError(
            "Steady conduction needs a prescribed temperature on at least one facet."
        )
    bcs = []
    for group, value in enumerate(dvalues, start=1):
        dofs = dolfinx.fem.locate_dofs_topological(V, dtags.dim, dtags.find(group))
        bcs.append(dolfinx.fem.dirichletbc(value, dofs, V))

    degree = _estimate_quadrature_degree_of_geometry(pts0, cells0, comm)
    dx = ufl.Measure(
        "dx",
        domain=msh,
        metadata={} if degree is None else {"quadrature_degree": degree},
    )
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ntags)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    # Only Neumann loads do work in the compliance. Keep a valid zero
    # functional on the tape even for a purely volumetric load.
    flux = dolfinx.fem.Constant(msh, 0.0) * v * dx
    for group, value in enumerate(nvalues, start=1):
        flux += dolfinx.fem.Constant(msh, value) * v * ds(group)

    pyadjoint.set_working_tape(pyadjoint.Tape())
    pyadjoint.continue_annotation()
    # Record at uniform density and zero source. Replay replaces both.
    rho = dolfinx_adjoint.Function(Q, name="rho")
    rho.x.array[:] = 0.5
    source = dolfinx_adjoint.Function(Q, name="source")
    T = dolfinx_adjoint.Function(V, name="temperature")

    k_min = 1e-3 * k_max
    p = int(p_exp) if p_exp.is_integer() else p_exp
    conductivity = k_min + (k_max - k_min) * rho**p
    a = conductivity * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
    problem = dolfinx_adjoint.LinearProblem(
        a,
        flux + source * v * dx,
        u=T,
        bcs=bcs,
        petsc_options=_PETSC_OPTIONS,
        adjoint_petsc_options=_PETSC_OPTIONS,
    )
    problem.solve()
    compliance = dolfinx_adjoint.assemble_scalar(ufl.action(flux, T))
    error = dolfinx_adjoint.assemble_scalar(_nodal_misfit(T, target))
    controls = [pyadjoint.Control(rho), pyadjoint.Control(source)]
    Chat = pyadjoint.ReducedFunctional(compliance, controls)
    Ihat = pyadjoint.ReducedFunctional(error, controls)
    pyadjoint.pause_annotation()
    return {
        "Chat": Chat,
        "Ihat": Ihat,
        "error": error,
        "space": Q,
        "dofs": Q.dofmap.list[:n_owned, 0],
        "cells": msh.topology.original_cell_index[:n_owned],
        # Keep the shared forward and adjoint solvers alive.
        "problem": problem,
    }


def _get_reduced_functionals(*args: Any) -> dict[str, Any]:
    """Reuse the tape while mesh, boundary data, target and SIMP law match."""
    *arrays, k_max, p_exp = args
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(repr(array.shape).encode())
        digest.update(np.ascontiguousarray(array))
    digest.update(repr((k_max, p_exp)).encode())
    key = digest.hexdigest()
    if key not in _SETUP_CACHE:
        _SETUP_CACHE.clear()
        _SETUP_CACHE[key] = _build_reduced_functionals(*args)
    return _SETUP_CACHE[key]


def _solve_forward(
    rho: np.ndarray, source: np.ndarray, *args: Any
) -> tuple[dict[str, Any], float]:
    """Replay all blocks once, updating owned DG0 values and their ghosts."""
    entry = _get_reduced_functionals(*args)
    controls = []
    for field in (rho, source):
        fn = dolfinx_adjoint.Function(entry["space"])
        fn.x.array[entry["dofs"]] = field[entry["cells"]]
        fn.x.scatter_forward()
        controls.append(fn)
    compliance = entry["Chat"](controls)
    return entry, float(compliance)


def _objectives(*args: Any) -> tuple[float, float]:
    """Read both scalars from the same forward solve."""
    entry, compliance = _solve_forward(*args)
    # Replaying Chat also recomputes the misfit. Calling Ihat would solve again.
    return compliance, float(entry["error"].block_variable.saved_output)


def _gradients(
    cot_c: float, cot_i: float, rho: np.ndarray, source: np.ndarray, *args: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both control gradients in one sweep per nonzero cotangent."""
    entry, _ = _solve_forward(rho, source, *args)
    dofs = entry["dofs"]
    local = np.zeros((2, len(dofs)))
    for name, cot in (("Chat", cot_c), ("Ihat", cot_i)):
        if cot != 0.0:
            for grad, derivative in zip(local, entry[name].derivative(), strict=True):
                grad += cot * derivative.x.array[dofs]
    return tuple(
        mpi.gather_by_index(MPI.COMM_WORLD, entry["cells"], grad, len(rho))
        for grad in local
    )


# Fewest scalar degrees of freedom per MPI process (record: mpi-processes).
_DOFS_PER_PROCESS = 10_000


def _unpack(inputs: InputSchema) -> tuple[Any, ...]:
    """Strip inactive padding and zero-fill missing source and mask entries."""
    hm = inputs.hex_mesh
    pts = np.asarray(hm.points[: hm.n_points], dtype=np.float64)
    cells = np.asarray(hm.faces[: hm.n_faces], dtype=np.int64)
    rho = np.asarray(inputs.rho[: hm.n_faces], dtype=np.float64)
    if len(rho) != len(cells):
        raise ValueError("rho must contain a density for every active cell.")
    if np.any(cells < 0) or np.any(cells >= len(pts)):
        raise ValueError("Active HEX8 cells must reference active nodes.")
    source = np.zeros(len(cells))
    src = np.asarray(inputs.source[: hm.n_faces], dtype=np.float64)
    source[: len(src)] = src
    target = np.asarray(inputs.target_temperature[: hm.n_points], dtype=np.float64)

    def groups(bc: Any) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(len(pts), dtype=np.int32)
        if bc is None:
            return mask, np.empty(0)
        active = np.asarray(bc.mask[: hm.n_points], dtype=np.int32)
        mask[: len(active)] = active
        n_groups = int(mask.max(initial=0))
        if bc.values is None:  # Homogeneous Dirichlet data.
            return mask, np.zeros(n_groups)
        values = np.asarray(bc.values, dtype=np.float64)
        if values.shape[1] != 1 or len(values) < n_groups:
            raise ValueError("Each thermal boundary group needs a scalar value.")
        return mask, values[:, 0]

    dm, dv = groups(inputs.boundary_conditions.dirichlet)
    nm, nv = groups(inputs.boundary_conditions.neumann)
    return (
        np.clip(rho, 0.0, 1.0),
        source,
        pts,
        cells,
        dm,
        dv,
        nm,
        nv,
        target,
        inputs.k_max,
        inputs.p_exp,
    )


def apply(inputs: InputSchema) -> OutputSchema:
    """Solve steady conduction and evaluate flux work and nodal misfit."""
    processes = mpi.process_count(inputs.hex_mesh.n_points, _DOFS_PER_PROCESS)
    compliance, error = mpi.run(_objectives, *_unpack(inputs), processes=processes)
    return OutputSchema(
        thermal_compliance=np.float32(compliance),
        identification_error=np.float32(error),
    )


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """Replay the requested point and return gradients in padded input order."""
    assert vjp_inputs <= {"rho", "source"}
    assert vjp_outputs <= {"thermal_compliance", "identification_error"}
    result = {
        name: np.zeros_like(np.asarray(getattr(inputs, name)), dtype=np.float32)
        for name in vjp_inputs
    }
    cot_c, cot_i = (
        float(cotangent_vector.get(name, 0.0)) if name in vjp_outputs else 0.0
        for name in ("thermal_compliance", "identification_error")
    )
    if not result or (cot_c == 0.0 and cot_i == 0.0):
        return result

    processes = mpi.process_count(inputs.hex_mesh.n_points, _DOFS_PER_PROCESS)
    grad_rho, grad_source = mpi.run(
        _gradients, cot_c, cot_i, *_unpack(inputs), processes=processes
    )
    for name, grad in (("rho", grad_rho), ("source", grad_source)):
        if name in result:
            n = min(len(result[name]), len(grad))
            result[name][:n] = grad[:n]
    return result


def abstract_eval(abstract_inputs: InputSchema) -> dict:
    """Infer scalar shapes without solving."""
    return {
        "thermal_compliance": ShapeDType(shape=(), dtype="float32"),
        "identification_error": ShapeDType(shape=(), dtype="float32"),
    }
