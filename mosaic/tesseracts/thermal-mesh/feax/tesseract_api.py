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
from mosaic_shared.problems.thermal_mesh import (
    InputSchema as _CanonicalInputSchema,
)
from mosaic_shared.problems.thermal_mesh import (
    OutputSchema as _CanonicalOutputSchema,
)
from mosaic_shared.problems.thermal_mesh import check_steady
from mosaic_shared.schema_types import make_differentiable
from pydantic import model_validator
from tesseract_core.runtime import ShapeDType

K_MAX = 1.0
K_MIN = 1e-3 * K_MAX
PENAL = 3.0

_OUTPUTS = ("thermal_compliance", "identification_error")


class InputSchema(make_differentiable(_CanonicalInputSchema, ["rho", "source"])):
    """feax thermal solver input schema."""

    @model_validator(mode="after")
    def _check_steady(self) -> "InputSchema":
        check_steady(self, "feax")
        return self


class OutputSchema(make_differentiable(_CanonicalOutputSchema, list(_OUTPUTS))):
    """feax thermal solver output schema."""


#
# Helper functions
#


class HeatConduction(fe.Problem):
    """Steady heat conduction with SIMP conductivity, a cell source and surface fluxes.

    The residual is R = ∫ k ∇T·∇v dΩ − ∫ f v dΩ − ∮ q_n v dΓ. feax adds the mass
    map and the surface maps to the residual with a + sign, so both return the
    negated physical quantity.
    """

    def custom_init(self, fluxes: np.ndarray) -> None:
        """Store the prescribed influx q_n of every Neumann group, shape (n_groups,)."""
        self.fluxes = fluxes

    def get_tensor_map(self) -> Callable:
        """Fourier flux as a function of the temperature gradient and the density."""

        def flux(
            u_grad: jnp.ndarray, rho: jnp.ndarray, source: jnp.ndarray
        ) -> jnp.ndarray:
            k = K_MIN + (K_MAX - K_MIN) * rho**PENAL
            return k * u_grad

        return flux

    def get_mass_map(self) -> Callable:
        """Volumetric heat source, moved to the right-hand side."""

        def mass(
            u: jnp.ndarray, x: jnp.ndarray, rho: jnp.ndarray, source: jnp.ndarray
        ) -> jnp.ndarray:
            return -source * jnp.ones_like(u)

        return mass

    def get_surface_maps(self) -> list[Callable]:
        """One constant heat influx per Neumann group."""

        def make(q_n: float) -> Callable:
            def surface_map(u: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
                return -q_n * jnp.ones_like(u)

            return surface_map

        return [make(float(q)) for q in self.fluxes]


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
    """Build the compiled forward function and its VJP for one mesh and BC set.

    Args:
        pts: Mesh vertex positions, shape (n_points, 3).
        cells: Hexahedral cells, shape (n_cells, 8).
        boundary_conditions: Dict from MeshBC.model_dump().

    Returns:
        Tuple (forward, forward_vjp): forward(rho, source, target) ->
        (thermal_compliance, identification_error), and
        forward_vjp(rho, source, target, cotangents) -> (d_rho, d_source).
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
    fluxes = np.asarray(n_bc.get("values", np.zeros((0, 1))), dtype=np.float64).reshape(
        -1
    )
    problem = HeatConduction(
        mesh,
        vec=1,
        dim=3,
        ele_type="HEX8",
        location_fns=[_group_location_fn(n_mask, g + 1) for g in range(len(fluxes))],
        additional_info=(fluxes,),
    )

    d_mask = np.asarray(d_bc.get("mask", np.zeros(0, dtype=np.int32)))
    n_d_groups = int(d_mask.max()) if d_mask.size else 0
    raw_values = d_bc.get("values")
    d_values = (
        np.zeros(n_d_groups)
        if raw_values is None
        else np.asarray(raw_values, dtype=np.float64).reshape(-1)
    )
    dirichlet = fe.DirichletBCConfig(
        [
            fe.DirichletBCSpec(
                location=_group_location_fn(d_mask, g + 1),
                component=0,
                value=float(d_values[g]),
            )
            for g in range(n_d_groups)
        ]
    ).create_bc(problem)

    surface_vars = [() for _ in range(len(fluxes))]

    def params(rho: jnp.ndarray, source: jnp.ndarray) -> fe.TracedParams:
        return fe.TracedParams(volume_vars=(rho, source), surface_vars=surface_vars)

    uniform = fe.TracedParams.create_cell_var(problem, 0.5)
    solver = fe.create_solver(
        problem,
        dirichlet,
        solver_options=fe.DirectSolverOptions(),
        linear=True,
        traced_params=params(uniform, jnp.zeros_like(uniform)),
    )
    initial = fe.zero_like_initial_guess(problem, dirichlet)
    compliance_of = gene.create_dynamic_compliance_fn(problem)
    n_nodes = len(pts)

    def forward_fn(
        rho: jnp.ndarray, source: jnp.ndarray, target: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        sol = solver(params(rho, source), initial)
        temperature = sol[:n_nodes]
        n = min(n_nodes, target.shape[0])
        error = jnp.sum((temperature[:n] - target[:n]) ** 2)
        return compliance_of(sol, surface_vars), error

    def forward_vjp_fn(
        rho: jnp.ndarray,
        source: jnp.ndarray,
        target: jnp.ndarray,
        cotangents: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        _, pullback = jax.vjp(lambda r, s: forward_fn(r, s, target), rho, source)
        return pullback(cotangents)

    result = (jax.jit(forward_fn), jax.jit(forward_vjp_fn))
    _setup_cache.clear()
    _setup_cache[cache_key] = result
    return result


def _cell_field(values: Any, n_cells: int) -> jnp.ndarray:
    """Active slice of a per-cell input, zero-padded when it is shorter."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)[:n_cells]
    return jnp.asarray(np.pad(arr, (0, n_cells - arr.shape[0])))


def _prepare(inputs: dict) -> tuple:
    """Return the compiled functions, the active inputs and the cell count."""
    n_points = int(inputs["hex_mesh"]["n_points"])
    n_cells = int(inputs["hex_mesh"]["n_faces"])
    forward, forward_vjp = setup(
        pts=np.asarray(inputs["hex_mesh"]["points"])[:n_points],
        cells=np.asarray(inputs["hex_mesh"]["faces"])[:n_cells],
        boundary_conditions=inputs["boundary_conditions"],
    )
    rho = _cell_field(inputs["rho"], n_cells)
    source = _cell_field(inputs["source"], n_cells)
    target = jnp.asarray(inputs["target_temperature"], dtype=jnp.float64).reshape(-1)
    return forward, forward_vjp, rho, source, target, n_cells


#
# Tesseract endpoints
#


def apply(inputs: InputSchema) -> OutputSchema:
    """Compute the thermal compliance and the identification error."""
    forward, _, rho, source, target, _ = _prepare(inputs.model_dump())
    compliance, error = forward(rho, source, target)
    return {
        "thermal_compliance": np.asarray(compliance, dtype=np.float32),
        "identification_error": np.asarray(error, dtype=np.float32),
    }


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """Compute the vector-Jacobian product w.r.t. the density and the source.

    Args:
        inputs: InputSchema instance containing input parameters and density field.
        vjp_inputs: Set of input variable names for which to compute gradients.
        vjp_outputs: Set of output variable names with respect to which to compute gradients.
        cotangent_vector: Dictionary containing cotangent vectors for the specified outputs.

    Returns:
        Dictionary containing the vector-Jacobian product for the specified inputs.
    """
    assert vjp_inputs <= {"rho", "source"}
    assert vjp_outputs <= set(_OUTPUTS)

    inputs_dict = inputs.model_dump()
    _, forward_vjp, rho, source, target, n_cells = _prepare(inputs_dict)
    cotangents = tuple(
        jnp.asarray(cotangent_vector[name], dtype=jnp.float64)
        if name in vjp_outputs
        else jnp.zeros(())
        for name in _OUTPUTS
    )
    grads = dict(
        zip(
            ("rho", "source"), forward_vjp(rho, source, target, cotangents), strict=True
        )
    )

    out = {}
    for name in vjp_inputs:
        # Cells beyond the active slice do not enter the solve: zero gradient.
        full = np.zeros(np.shape(inputs_dict[name]), dtype=np.float32)
        n = min(n_cells, full.shape[0])
        full[:n] = np.asarray(grads[name])[:n]
        out[name] = full
    return out


def abstract_eval(abstract_inputs: InputSchema) -> dict:
    """Calculate output shape of apply from the shape of its inputs."""
    return {name: ShapeDType(shape=(), dtype="float32") for name in _OUTPUTS}
