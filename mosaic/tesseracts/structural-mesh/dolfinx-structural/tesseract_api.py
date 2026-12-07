# Copyright 2026 Jørgen Schartum Dokken
# SPDX-License-Identifier: Apache-2.0

"""Linear elasticity topology optimisation on an arbitrary hexahedral mesh.

Uses DOLFINx 0.11 + dolfinx-adjoint to solve 3-D linear elasticity with SIMP
material interpolation and compute the adjoint gradient of the structural
compliance objective.

dolfinx-adjoint overloads ``Function``, ``LinearProblem`` and
``assemble_scalar`` to record a pyadjoint tape. The forward and adjoint linear
solvers are built once per ``LinearProblem`` and reused by every replay of
the tape, and the adjoint solve takes its own PETSc options.

Problems with enough degrees of freedom run on several MPI processes (see
``_DOFS_PER_PROCESS``) through ``mosaic_shared.mpi``. Every function except
the endpoints and ``_unpack`` runs on every process.
"""

import hashlib
from typing import Any

import basix.ufl
import dolfinx
import dolfinx.fem.petsc  # registers the PETSc backend used by LinearProblem
import dolfinx.la.petsc
import dolfinx_adjoint
import numpy as np
import pyadjoint
import ufl
from mosaic_shared import mpi
from mosaic_shared.problems.structural_mesh import (
    InputSchema as _CanonicalInputSchema,
)
from mosaic_shared.problems.structural_mesh import (
    OutputSchema as _CanonicalOutputSchema,
)
from mosaic_shared.schema_types import make_differentiable
from mpi4py import MPI
from petsc4py import PETSc
from pydantic import Field
from tesseract_core.runtime import ShapeDType


class InputSchema(make_differentiable(_CanonicalInputSchema, ["rho"])):
    """Inputs for the DOLFINx linear elasticity solver, with material parameters."""

    E_max: float = Field(
        default=70000.0,
        description="Young's modulus of the fully solid material.",
    )
    nu: float = Field(
        default=0.3,
        description="Poisson's ratio.",
    )
    xmin: float = Field(
        default=1e-3,
        description="Void stiffness ratio (E_min = xmin * E_max).",
    )
    penal: int | float = Field(
        default=3,
        description=(
            "SIMP penalisation exponent (E(rho) = E_min + (E_max-E_min)*rho^penal). "
            "An integer is kept as an integer, which UFL integrates exactly."
        ),
    )


class OutputSchema(make_differentiable(_CanonicalOutputSchema, ["compliance"])):
    """DOLFINx structural solver output schema."""


# Conjugate gradients with algebraic multigrid (PETSc GAMG) for the forward and
# the adjoint solve, with the rigid-body modes as near-nullspace (see
# `_rigid_body_modes`). The relative tolerance matches torch-fem's CG.
_PETSC_OPTIONS = {
    "ksp_type": "cg",
    "ksp_rtol": 1e-6,
    "pc_type": "gamg",
    # SOR smoothing: the default Chebyshev smoother's eigenvalue estimate is too
    # low on near-0/1 designs, and CG then stops with an indefinite preconditioner.
    "mg_levels_ksp_type": "richardson",
    "mg_levels_pc_type": "sor",
    "ksp_error_if_not_converged": True,
}
# Direct LU with MUMPS, as in the FEniCS and Firedrake tesseracts. Uncomment to
# compare; the rigid-body near-nullspace is then unused.
# _PETSC_OPTIONS = {
#     "ksp_type": "preonly",
#     "pc_type": "lu",
#     "pc_factor_mat_solver_type": "mumps",
# }


# ---------------------------------------------------------------------------
# Mesh, quadrature and boundary helpers
# ---------------------------------------------------------------------------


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
    the Q1 stiffness integrand with a cellwise-constant E has degree <= 2 in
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


def _tag_boundary_facets(
    msh: dolfinx.mesh.Mesh, node_mask: np.ndarray
) -> dolfinx.mesh.MeshTags:
    """Tag each boundary facet with group k if all its vertices carry mask k > 0.

    Works for both Neumann (traction) and Dirichlet (displacement) groups.
    The node mask (in input numbering) becomes vertex tags through
    ``distribute_entity_data``; the facets incident to any tagged vertex are
    then restricted to exterior facets whose 4 vertices all carry the same
    group.
    Requiring all vertices keeps a single-element corner patch from also
    tagging the neighbouring facets that share an edge or a vertex with it.

    Args:
        msh: DOLFINx mesh built by :func:`_build_mesh`.
        node_mask: Integer per input node; group index (1-based), 0 = none.

    Returns:
        Facet MeshTags with value k on the facets of group k.
    """
    tdim = msh.topology.dim
    fdim = tdim - 1
    topology = msh.topology
    topology.create_connectivity(fdim, tdim)
    topology.create_connectivity(fdim, 0)
    topology.create_connectivity(0, fdim)

    # Node mask -> vertex tags (input node index = input vertex index for Q1).
    mask = np.asarray(node_mask, dtype=np.int32)
    marked = np.flatnonzero(mask > 0).astype(np.int64)
    entities, values = dolfinx.io.distribute_entity_data(
        msh, 0, marked.reshape(-1, 1), mask[marked]
    )
    vertex_tags = dolfinx.mesh.meshtags_from_entities(
        msh, 0, dolfinx.graph.adjacencylist(entities.astype(np.int32)), values
    )

    # Group of every local vertex, owned and ghost: tags may land on either
    # copy of a shared vertex, so send them to the owner, then back out.
    group = dolfinx.la.vector(topology.index_map(0), 1, dtype=np.int32)
    group.array[vertex_tags.indices] = vertex_tags.values
    group.scatter_reverse(dolfinx.la.InsertMode.insert)
    group.scatter_forward()
    vertex_group = group.array

    # Exterior facets touching a tagged vertex (sorted, unique).
    candidates = np.intersect1d(
        dolfinx.mesh.compute_incident_entities(topology, vertex_tags.indices, 0, fdim),
        dolfinx.mesh.exterior_facet_indices(topology),
    )
    # Every facet of a hexahedral mesh is a quadrilateral: 4 vertices each.
    facet_vertices = topology.connectivity(fdim, 0).array.reshape(-1, 4)
    g = vertex_group[facet_vertices[candidates]]
    keep = (g[:, 0] > 0) & np.all(g == g[:, :1], axis=1)
    return dolfinx.mesh.meshtags(
        msh, fdim, candidates[keep].astype(np.int32), g[keep, 0].astype(np.int32)
    )


def _rigid_body_modes(V: dolfinx.fem.FunctionSpace) -> PETSc.NullSpace:
    """The six rigid-body modes of 3-D elasticity, orthonormalised.

    Used as the near-nullspace of the stiffness matrix, from which GAMG builds
    coarse spaces that represent translations and rotations exactly.
    """
    n_local = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n_local]
    basis = [dolfinx.la.vector(V.dofmap.index_map, 3) for _ in range(6)]
    b = [vec.array.reshape(-1, 3) for vec in basis]
    for k in range(3):  # translations
        b[k][:n_local, k] = 1.0
    b[3][:n_local, 0], b[3][:n_local, 1] = -x[:, 1], x[:, 0]  # rotations
    b[4][:n_local, 1], b[4][:n_local, 2] = -x[:, 2], x[:, 1]
    b[5][:n_local, 0], b[5][:n_local, 2] = x[:, 2], -x[:, 0]
    dolfinx.la.orthonormalize(basis)
    vectors = [dolfinx.la.petsc.create_vector_wrap(vec) for vec in basis]
    return PETSc.NullSpace().create(vectors=vectors, comm=V.mesh.comm)


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------
#
# `_SETUP_CACHE` holds one replayable `ReducedFunctional` per (mesh, BC,
# material) combination, i.e. every input except rho. Building it does one
# real solve: mesh, function spaces, facet tags, forms and one annotated
# solve. Later calls replay it at a new rho with `Jhat(rho)`, which reuses
# dolfinx-adjoint's forward and adjoint solvers.
#
# The VJP replays the tape at the rho it is given instead of reusing the
# forward solution of a preceding `apply`, like every other solver's VJP
# endpoint, so that VJP costs stay comparable.

_SETUP_CACHE: dict[str, dict[str, Any]] = {}


def _setup_cache_key(*arrays: np.ndarray, params: tuple[float, ...]) -> str:
    """Hash everything the ReducedFunctional's graph depends on (all but rho)."""
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(repr(params).encode())
    return h.hexdigest()


def _build_reduced_functional(
    pts: np.ndarray,
    cells: np.ndarray,
    dirichlet_mask_vals: np.ndarray,
    dirichlet_values_vals: np.ndarray,
    neumann_mask_vals: np.ndarray,
    neumann_values_vals: np.ndarray,
    E_max: float,
    nu: float,
    xmin: float,
    penal: float,
) -> dict[str, Any]:
    """One-time setup for a (mesh, BC, material) combination.

    Solves 3-D linear elasticity
        -div(sigma(u)) = 0    in Omega
    with SIMP stiffness
        E(rho) = E_min + (E_max - E_min) * rho^penal    (E_min = xmin * E_max)
    Dirichlet groups prescribe u, Neumann groups a traction t. The objective
    is the compliance C = F^T U = assemble(action(L, u)).

    Returns:
        ``{"Jhat", "rho_dofs", "cell_to_input", ...}``: the ReducedFunctional,
        the DG0 dof of each owned cell, and the input index of each owned cell.
    """
    comm = MPI.COMM_WORLD
    pts0, cells0, dmask0, nmask0 = _root_only(
        comm, pts, cells, dirichlet_mask_vals, neumann_mask_vals
    )
    msh = _build_mesh(pts0, cells0, comm)
    tdim = msh.topology.dim
    fdim = tdim - 1
    n_owned = msh.topology.index_map(tdim).size_local
    cell_to_input = np.asarray(
        msh.topology.original_cell_index[:n_owned], dtype=np.int64
    )

    V = dolfinx.fem.functionspace(msh, ("Lagrange", 1, (3,)))
    Q = dolfinx.fem.functionspace(msh, ("DG", 0))
    rho_dofs = Q.dofmap.list[:n_owned, 0]

    neumann_tags = _tag_boundary_facets(msh, nmask0)
    dirichlet_tags = _tag_boundary_facets(msh, dmask0)

    q_deg = _estimate_quadrature_degree_of_geometry(pts0, cells0, comm)
    dx = ufl.Measure(
        "dx",
        domain=msh,
        metadata={} if q_deg is None else {"quadrature_degree": q_deg},
    )
    ds = ufl.Measure("ds", domain=msh, subdomain_data=neumann_tags)

    pyadjoint.set_working_tape(pyadjoint.Tape())
    pyadjoint.continue_annotation()

    # Arbitrary initial density: every evaluation replays the tape at the
    # real rho via `Jhat(rho)`.
    rho_fn = dolfinx_adjoint.Function(Q, name="rho")
    rho_fn.x.array[:] = 0.5

    # An integer-valued exponent is passed as an int: UFL estimates rho**3 as
    # 3 * degree(rho) = 0, but rho**3.0 as degree(rho) + 2.
    p = int(penal) if float(penal).is_integer() else penal
    E_min = xmin * E_max
    E = E_min + (E_max - E_min) * rho_fn**p
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))

    def eps(w: Any) -> Any:
        return ufl.sym(ufl.grad(w))

    def sig(w: Any) -> Any:
        return lam * ufl.tr(eps(w)) * ufl.Identity(3) + 2 * mu * eps(w)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(sig(u), eps(v)) * dx

    zero = dolfinx.fem.Constant(msh, np.zeros(3))
    L = ufl.inner(zero, v) * dx
    for k in range(neumann_values_vals.shape[0]):
        t_k = dolfinx.fem.Constant(msh, np.asarray(neumann_values_vals[k], float))
        L = L + ufl.inner(t_k, v) * ds(k + 1)

    bcs = []
    for k in range(dirichlet_values_vals.shape[0]):
        dofs = dolfinx.fem.locate_dofs_topological(V, fdim, dirichlet_tags.find(k + 1))
        bcs.append(
            dolfinx.fem.dirichletbc(
                np.asarray(dirichlet_values_vals[k], dtype=np.float64), dofs, V
            )
        )

    uh = dolfinx_adjoint.Function(V, name="u")
    problem = dolfinx_adjoint.LinearProblem(
        a,
        L,
        u=uh,
        bcs=bcs,
        petsc_options=_PETSC_OPTIONS,
        adjoint_petsc_options=_PETSC_OPTIONS,
    )
    # GAMG needs the rigid-body modes on both operators. dolfinx-adjoint has no
    # public hook for the adjoint operator yet, so it is reached through the
    # problem's (private) shared adjoint solver.
    near_nullspace = _rigid_body_modes(V)
    problem.A.setNearNullSpace(near_nullspace)
    # mosaic-intervention: adjoint-near-nullspace
    problem._get_or_build_adjoint_solver().A.setNearNullSpace(near_nullspace)
    # mosaic-intervention-end: adjoint-near-nullspace
    problem.solve()

    # Compliance C = F^T U, recorded on the tape.
    J = dolfinx_adjoint.assemble_scalar(ufl.action(L, uh))
    Jhat = pyadjoint.ReducedFunctional(J, pyadjoint.Control(rho_fn))
    pyadjoint.pause_annotation()

    return {
        "Jhat": Jhat,
        "rho_space": Q,
        "rho_dofs": rho_dofs,
        "cell_to_input": cell_to_input,
        # Keep the problem alive: its solvers are shared by the tape's blocks.
        "problem": problem,
    }


def _get_reduced_functional(*args: Any) -> dict[str, Any]:
    """Build (or fetch) the cached ReducedFunctional for this combination."""
    *arrays, E_max, nu, xmin, penal = args
    key = _setup_cache_key(*arrays, params=(E_max, nu, xmin, penal))
    entry = _SETUP_CACHE.get(key)
    if entry is None:
        _SETUP_CACHE.clear()
        entry = _build_reduced_functional(*args)
        _SETUP_CACHE[key] = entry
    return entry


def _solve_forward(rho_values: np.ndarray, *args: Any) -> dict[str, Any]:
    """Evaluate compliance at this rho by replaying the cached tape."""
    entry = _get_reduced_functional(*args)
    rho_fn = dolfinx_adjoint.Function(entry["rho_space"])
    # Every process holds the full rho; each sets its owned cells, then the
    # ghost cells are updated from their owners.
    rho_fn.x.array[entry["rho_dofs"]] = np.clip(
        rho_values[entry["cell_to_input"]], 0.0, 1.0
    )
    rho_fn.x.scatter_forward()
    J = entry["Jhat"](rho_fn)
    return {**entry, "J": J, "n_input_cells": len(rho_values)}


def _gradient_from_state(state: dict[str, Any]) -> np.ndarray:
    """Adjoint gradient dC/drho around the point of the last `Jhat(rho)` call.

    Each process holds the gradient on its owned cells; they are gathered into
    the input cell order on every process.
    """
    dJ = state["Jhat"].derivative()
    comm = state["rho_space"].mesh.comm
    indices = comm.allgather(state["cell_to_input"])
    values = comm.allgather(dJ.x.array[state["rho_dofs"]])
    dJ_input = np.zeros(state["n_input_cells"])
    dJ_input[np.concatenate(indices)] = np.concatenate(values)
    return dJ_input


def _compliance(rho_values: np.ndarray, *args: Any) -> float:
    """Compliance at this rho."""
    return float(_solve_forward(rho_values, *args)["J"])


def _compliance_gradient(rho_values: np.ndarray, *args: Any) -> np.ndarray:
    """dC/drho at this rho, in input cell order."""
    return _gradient_from_state(_solve_forward(rho_values, *args))


# Fewest degrees of freedom per MPI process (record: mpi-processes). Smaller
# problems run in one process, in the server.
_DOFS_PER_PROCESS = 10_000


def _processes(args: tuple[Any, ...]) -> int:
    """MPI processes for the mesh in ``args`` (as returned by `_unpack`)."""
    pts = args[0]
    return mpi.process_count(3 * len(pts), _DOFS_PER_PROCESS)


def _unpack(inputs: InputSchema) -> tuple[np.ndarray, tuple[Any, ...]]:
    """Active slices of the padded inputs, in the order the helpers take them."""
    hm = inputs.hex_mesh
    pts = np.asarray(hm.points[: hm.n_points], dtype=np.float64)
    cells = np.asarray(hm.faces[: hm.n_faces], dtype=np.int64)
    rho_values = np.asarray(inputs.rho[: hm.n_faces], dtype=np.float64)
    # DOLFINx drops nodes no cell uses, after which the per-node boundary
    # masks no longer line up with the mesh's input node numbering.
    if len(np.unique(cells)) != len(pts):
        raise ValueError(
            "Every node in hex_mesh.points[:n_points] must belong to at least "
            "one cell in hex_mesh.faces[:n_faces]."
        )

    def node_mask(mask: Any) -> np.ndarray:
        """One entry per active node: padding dropped, missing entries 0."""
        raw = np.asarray(mask if mask is not None else [], dtype=np.int64)
        out = np.zeros(hm.n_points, dtype=np.int64)
        n = min(hm.n_points, raw.size)
        out[:n] = raw[:n]
        return out

    bc = inputs.boundary_conditions
    dm = node_mask(bc.dirichlet.mask if bc.dirichlet else None)
    dv = np.asarray(
        bc.dirichlet.values
        if bc.dirichlet and bc.dirichlet.values is not None
        else np.zeros((1, 3)),  # one group with zero displacement
        dtype=np.float64,
    )
    nm = node_mask(bc.neumann.mask if bc.neumann else None)
    nv = np.asarray(
        bc.neumann.values if bc.neumann else np.zeros((0, 3)), dtype=np.float64
    )
    args = (pts, cells, dm, dv, nm, nv, inputs.E_max, inputs.nu, inputs.xmin)
    return rho_values, (*args, inputs.penal)


# ---------------------------------------------------------------------------
# Tesseract endpoints
# ---------------------------------------------------------------------------


def apply(inputs: InputSchema) -> OutputSchema:
    """Forward pass: solve linear elasticity and return the compliance."""
    rho_values, args = _unpack(inputs)
    J = mpi.run(_compliance, rho_values, *args, processes=_processes(args))
    return OutputSchema(compliance=np.float32(J))


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """VJP via dolfinx-adjoint: gradient of the compliance w.r.t. rho.

    Replays the forward problem at the rho it is given (``Jhat(rho)``), then
    solves the adjoint (``Jhat.derivative()``), reusing the cached solvers.
    """
    assert vjp_inputs <= {"rho"}
    assert vjp_outputs <= {"compliance"}

    if "rho" not in vjp_inputs:
        return {}

    cot_c = float(cotangent_vector.get("compliance", 0.0))
    grad_rho = np.zeros(len(np.asarray(inputs.rho)), dtype=np.float32)
    if cot_c == 0.0:
        return {"rho": grad_rho}

    rho_values, args = _unpack(inputs)
    dJ = mpi.run(_compliance_gradient, rho_values, *args, processes=_processes(args))
    n = inputs.hex_mesh.n_faces
    grad_rho[:n] = (cot_c * dJ).astype(np.float32)
    return {"rho": grad_rho}


def abstract_eval(abstract_inputs: InputSchema) -> dict:
    """Shape inference without running the solver."""
    return {"compliance": ShapeDType(shape=(), dtype="float32")}
