# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from collections.abc import Callable
from typing import Any

import feax as fe
import jax
import jax.numpy as jnp
import numpy as np
from feax import gene
from mosaic_shared.problems.structural_mesh import (
    InputSchema as _CanonicalInputSchema,
)
from mosaic_shared.problems.structural_mesh import (
    OutputSchema as _CanonicalOutputSchema,
)
from mosaic_shared.schema_types import make_differentiable
from tesseract_core.runtime import ShapeDType

E_MAX = 70.0e3
E_MIN = 1e-3 * E_MAX
PENAL = 3.0
NU = 0.3


class InputSchema(make_differentiable(_CanonicalInputSchema, ["rho"])):
    """feax structural solver input schema."""


class OutputSchema(make_differentiable(_CanonicalOutputSchema, ["compliance"])):
    """feax structural solver output schema."""


#
# Helper functions
#


class Elasticity(fe.Problem):
    """Linear elasticity with SIMP stiffness and dead surface tractions."""

    def custom_init(self, tractions: np.ndarray) -> None:
        """Store the traction vector of every Neumann group, shape (n_groups, 3)."""
        self.tractions = tractions

    def get_tensor_map(self) -> Callable:
        """Stress as a function of the displacement gradient and the cell density."""

        def stress(u_grad: jnp.ndarray, rho: jnp.ndarray) -> jnp.ndarray:
            E = E_MIN + (E_MAX - E_MIN) * rho**PENAL
            mu = E / (2.0 * (1.0 + NU))
            lmbda = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return lmbda * jnp.trace(epsilon) * jnp.eye(self.dim) + 2.0 * mu * epsilon

        return stress

    def get_surface_maps(self) -> list[Callable]:
        """One constant traction per Neumann group."""

        def make(traction: np.ndarray) -> Callable:
            def surface_map(u: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
                return jnp.asarray(traction)

            return surface_map

        return [make(t) for t in self.tractions]


def _group_location_fn(mask: np.ndarray, group: int) -> Callable:
    """Location function selecting the nodes of one mask group by node index."""
    in_group = jnp.asarray(mask == group)

    def location(point: jnp.ndarray, index: jnp.ndarray) -> jnp.ndarray:
        return in_group[index]

    return location


# Module-level cache for the compiled solver, keyed on everything `setup`
# depends on (mesh and BCs), to avoid re-compilation on every forward/VJP
# call. It holds the current setup only, so memory does not grow with every
# mesh a sweep visits.
_setup_cache: dict = {}


def _setup_cache_key(
    pts: np.ndarray, cells: np.ndarray, boundary_conditions: dict | None
) -> str:
    """Hash the mesh and boundary conditions that `setup` depends on."""
    bc = boundary_conditions or {}
    arrays = [pts, cells]
    for kind in ("dirichlet", "neumann"):
        group = bc.get(kind) or {}
        arrays += [group.get("mask"), group.get("values")]
    h = hashlib.sha256()
    for arr in arrays:
        if arr is None:
            h.update(b"none")
            continue
        arr = np.ascontiguousarray(arr)
        h.update(f"{arr.dtype}{arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def setup(
    pts: np.ndarray, cells: np.ndarray, boundary_conditions: dict | None
) -> tuple[Callable, Callable]:
    """Build the compiled compliance function and its VJP for one mesh and BC set.

    Args:
        pts: Mesh vertex positions, shape (n_points, 3).
        cells: Hexahedral cells, shape (n_cells, 8).
        boundary_conditions: Dict from MeshBC.model_dump().

    Returns:
        Tuple (compliance, compliance_vjp): compliance(rho) -> scalar and
        compliance_vjp(rho, cotangent) -> array of rho's shape.
    """
    cache_key = _setup_cache_key(pts, cells, boundary_conditions)
    if cache_key in _setup_cache:
        return _setup_cache[cache_key]

    bc = boundary_conditions or {}
    d_bc = bc.get("dirichlet") or {}
    n_bc = bc.get("neumann") or {}

    mesh = fe.Mesh(
        np.asarray(pts, dtype=np.float64), np.asarray(cells), ele_type="HEX8"
    )

    n_mask = np.asarray(n_bc.get("mask", np.zeros(0, dtype=np.int32)))
    tractions = np.asarray(
        n_bc.get("values", np.zeros((0, 3))), dtype=np.float64
    ).reshape(-1, 3)
    problem = Elasticity(
        mesh,
        vec=3,
        dim=3,
        ele_type="HEX8",
        location_fns=[
            _group_location_fn(n_mask, g + 1) for g in range(len(tractions))
        ],
        additional_info=(tractions,),
    )

    d_mask = np.asarray(d_bc.get("mask", np.zeros(0, dtype=np.int32)))
    n_d_groups = int(d_mask.max()) if d_mask.size else 0
    raw_values = d_bc.get("values")
    d_values = (
        np.zeros((n_d_groups, 3))
        if raw_values is None
        else np.asarray(raw_values, dtype=np.float64)
    )
    dirichlet = fe.DirichletBCConfig(
        [
            fe.DirichletBCSpec(
                location=_group_location_fn(d_mask, g + 1),
                component=component,
                value=float(d_values[g, component]),
            )
            for g in range(n_d_groups)
            for component in range(3)
        ]
    ).create_bc(problem)

    surface_vars = [() for _ in range(len(tractions))]

    def params(rho: jnp.ndarray) -> fe.TracedParams:
        return fe.TracedParams(volume_vars=(rho,), surface_vars=surface_vars)

    traced_params = params(fe.TracedParams.create_cell_var(problem, 0.5))
    solver = fe.create_solver(
        problem,
        dirichlet,
        solver_options=fe.DirectSolverOptions(),
        linear=True,
        traced_params=traced_params,
    )
    initial = fe.zero_like_initial_guess(problem, dirichlet)
    compliance_of = gene.create_dynamic_compliance_fn(problem)

    def compliance_fn(rho: jnp.ndarray) -> jnp.ndarray:
        sol = solver(params(rho), initial)
        return compliance_of(sol, surface_vars)

    def compliance_vjp_fn(rho: jnp.ndarray, cotangent: jnp.ndarray) -> jnp.ndarray:
        return jax.vjp(compliance_fn, rho)[1](cotangent)[0]

    result = (jax.jit(compliance_fn), jax.jit(compliance_vjp_fn))
    _setup_cache.clear()
    _setup_cache[cache_key] = result
    return result


def _prepare(inputs: dict) -> tuple[Callable, Callable, jnp.ndarray, int]:
    """Return the compiled functions, the active densities and their count."""
    n_points = int(inputs["hex_mesh"]["n_points"])
    n_cells = int(inputs["hex_mesh"]["n_faces"])
    compliance, compliance_vjp = setup(
        pts=np.asarray(inputs["hex_mesh"]["points"])[:n_points],
        cells=np.asarray(inputs["hex_mesh"]["faces"])[:n_cells],
        boundary_conditions=inputs["boundary_conditions"],
    )
    rho = jnp.asarray(inputs["rho"], dtype=jnp.float64)[:n_cells]
    return compliance, compliance_vjp, rho, n_cells


#
# Tesseract endpoints
#


def apply(inputs: InputSchema) -> OutputSchema:
    """Compute the compliance of the structure given a density field."""
    compliance, _, rho, _ = _prepare(inputs.model_dump())
    return {"compliance": np.asarray(compliance(rho), dtype=np.float32)}


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """Compute the vector-Jacobian product of the compliance w.r.t. the density.

    Args:
        inputs: InputSchema instance containing input parameters and density field.
        vjp_inputs: Set of input variable names for which to compute gradients.
        vjp_outputs: Set of output variable names with respect to which to compute gradients.
        cotangent_vector: Dictionary containing cotangent vectors for the specified outputs.

    Returns:
        Dictionary containing the vector-Jacobian product for the specified inputs.
    """
    assert vjp_inputs <= {"rho"}
    assert vjp_outputs <= {"compliance"}
    if not vjp_inputs:
        return {}

    inputs_dict = inputs.model_dump()
    _, compliance_vjp, rho, n_cells = _prepare(inputs_dict)
    cotangent = (
        jnp.asarray(cotangent_vector["compliance"], dtype=jnp.float64)
        if "compliance" in vjp_outputs
        else jnp.zeros(())
    )
    # Cells beyond the active slice do not enter the solve: zero gradient.
    grad = np.zeros(np.shape(inputs_dict["rho"]), dtype=np.float32)
    grad[:n_cells] = np.asarray(compliance_vjp(rho, cotangent))
    return {"rho": grad}


def abstract_eval(abstract_inputs: InputSchema) -> dict:
    """Calculate output shape of apply from the shape of its inputs."""
    return {"compliance": ShapeDType(shape=(), dtype="float32")}
