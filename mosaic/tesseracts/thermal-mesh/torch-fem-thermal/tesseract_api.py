# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thermal topology optimisation on a structured hexahedral mesh via torch-fem.

Uses Meyer-Nils/torch-fem `SolidHeat` (HEX8 Galerkin) with PyTorch autograd
for SIMP topology-optimisation sensitivities.  This is the first PyTorch
backend on thermal-mesh and the first GPU-native thermal VJP path in Mosaic.

SIMP conductivity:
    k(ρ) = k_min + (k_max − k_min) · ρ^p    (k_min = 1e-3 · k_max)

Objective:
    C = ∮_Γ_N q_n · T dΓ    (implemented as Σ f_ext · T_nodal)

Source-identification objective:
    E = Σ_i (T_i − T_target_i)^2

PyTorch autograd differentiates the steady SolidHeat solve or the sequence of
torch-fem sparse solves in backward Euler. Both objectives use the final temperature.
"""

from typing import Any

import numpy as np
import torch
from mosaic_shared.problems.thermal_mesh import (
    InputSchema as _CanonicalInputSchema,
)
from mosaic_shared.problems.thermal_mesh import (
    OutputSchema as _CanonicalOutputSchema,
)
from mosaic_shared.schema_types import make_differentiable
from pydantic import Field
from tesseract_core.runtime import ShapeDType
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torchfem import SolidHeat
from torchfem.materials import IsotropicConductivity3D
from torchfem.sparse import differentiable_sparse_solve


class InputSchema(make_differentiable(_CanonicalInputSchema, ["rho", "source"])):
    """Inputs for torch-fem thermal solver (canonical + SIMP material params)."""

    k_max: float = Field(
        default=1.0,
        description="Maximum thermal conductivity (fully solid material).",
    )
    p_exp: float = Field(
        default=3.0,
        description="SIMP penalisation exponent p (k(ρ) = k_min + (k_max−k_min)·ρ^p).",
    )

    adjoint_checkpoints: int | None = Field(
        default=None,
        ge=1,
        description=(
            "thermal-transient only: keep this many temperature snapshots in memory "
            "and recompute each segment once during backpropagation (torch.utils.checkpoint). "
            "None keeps the full autograd graph."
        ),
    )


class OutputSchema(
    make_differentiable(
        _CanonicalOutputSchema, ["thermal_compliance", "identification_error"]
    )
):
    """Torch-FEM thermal solver output schema."""


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

# Explicit CG keeps both steady and transient solves on CUDA. By default,
# torch-fem solves systems below 10,000 degrees of freedom directly on CPU.
#
# The steady benchmark's checks were unchanged from 1e-12 to 1e-6. On its
# small forward meshes CG reached round-off before its first residual test.
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SOLVE_KWARGS: dict[str, Any] = (
    {"method": "cg", "preconditioner": "jacobi", "stol": 1e-6}
    if _DEVICE.type == "cuda"
    else {}
)
_DTYPE = torch.float64  # torch-fem defaults to float64 for solver stability

# torch-fem allocates auxiliary tensors without explicit dtype or device.
# Match the dtype globally and scope the device to each forward and backward.
torch.set_default_dtype(_DTYPE)
torch.use_deterministic_algorithms(True, warn_only=True)


# SIMP parameters (baked into the InputSchema defaults but kept here as fallbacks)
_K_MIN_RATIO = 1e-3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_mesh(
    points_np: np.ndarray, cells_np: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert numpy mesh arrays to torch tensors on the chosen device."""
    nodes = torch.as_tensor(points_np, dtype=_DTYPE)
    elements = torch.as_tensor(cells_np, dtype=torch.long)
    return nodes, elements


def _build_bc_tensors(
    model: SolidHeat, n_nodes: int, bc_dict: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build constraint / temperature / Neumann heat-flux tensors (all shape (n_nodes, 1)).

    - Dirichlet nodes: constraints[i]=True, temperatures[i]=value.
    - Neumann face flux: q_n integrated over the boundary faces whose nodes
      are all marked by the mask (the right face, or a strip of it).

    All boundary-condition tensors are allocated on the model device with the
    appropriate dtype (bool for the constraints mask, _DTYPE for the nodal
    temperature/heat-flux values) so they can be assigned directly to the
    corresponding ``model.*`` properties without a device hop.
    """
    constraints = torch.zeros(n_nodes, 1, dtype=torch.bool)
    temperatures = torch.zeros(n_nodes, 1, dtype=_DTYPE)
    heat_flux = torch.zeros(n_nodes, 1, dtype=_DTYPE)

    # --- Dirichlet ---
    d_bc = bc_dict.get("dirichlet") or {}
    d_mask = np.asarray(d_bc.get("mask", []), dtype=np.int32)
    d_vals_raw = d_bc.get("values")
    d_vals = (
        np.asarray(d_vals_raw, dtype=np.float64)
        if d_vals_raw is not None
        else np.zeros((0, 1), dtype=np.float64)
    )
    if d_mask.size > 0:
        mask = np.zeros(n_nodes, dtype=np.int32)
        mask[: min(n_nodes, d_mask.size)] = d_mask[:n_nodes]
        constrained = np.where(mask > 0)[0]
        if constrained.size > 0:
            groups = mask[constrained] - 1
            prescribed = (
                d_vals[groups, 0]
                if d_vals.size > 0
                else np.zeros(constrained.size, dtype=np.float64)
            )
            c_idx = torch.as_tensor(constrained, dtype=torch.long)
            constraints[c_idx, 0] = True
            temperatures[c_idx, 0] = torch.as_tensor(prescribed, dtype=_DTYPE)

    # --- Neumann flux (uniform q_n) on the marked boundary faces ---
    n_bc = bc_dict.get("neumann") or {}
    n_mask = np.asarray(n_bc.get("mask", []), dtype=np.int32)
    n_vals_raw = n_bc.get("values")
    n_vals = (
        np.asarray(n_vals_raw, dtype=np.float64)
        if n_vals_raw is not None
        else np.zeros((0, 1), dtype=np.float64)
    )
    if n_mask.size > 0 and n_vals.size > 0:
        mask = np.zeros(n_nodes, dtype=bool)
        mask[: min(n_nodes, n_mask.size)] = n_mask[:n_nodes] > 0
        if mask.any():
            heat_flux = model.integrate_surface_load(
                torch.as_tensor(mask),
                torch.tensor([float(n_vals[0, 0])], dtype=_DTYPE),
            )

    return constraints, temperatures, heat_flux


def _build_model(
    points_np: np.ndarray,
    cells_np: np.ndarray,
    bc_dict: dict,
    rho_t: torch.Tensor,
    source_t: torch.Tensor,
    k_max: float,
    p_exp: float,
) -> tuple[SolidHeat, torch.Tensor]:
    """Build the SIMP model and return the Neumann load separately for compliance."""
    n_nodes = points_np.shape[0]

    nodes, elements = _build_mesh(points_np, cells_np)

    # Base material at k_max; we scale per-element below via SIMP.
    material = IsotropicConductivity3D(kappa=float(k_max), rho=1.0)
    model = SolidHeat(nodes, elements, material)

    # Vectorise the material across elements (creates KAPPA of shape (n_elem, 3, 3))
    model.material = material.vectorize(model.n_elem)

    # SIMP scaling: k = k_min + (k_max - k_min) * rho^p
    #             = k_max · (k_min_ratio + (1 - k_min_ratio) · rho^p)
    simp_scale = _K_MIN_RATIO + (1.0 - _K_MIN_RATIO) * rho_t**p_exp  # (n_cells,)
    # model.material.KAPPA shape (n_cells, 3, 3); multiply elementwise along elem dim
    model.material.KAPPA = simp_scale[:, None, None] * model.material.KAPPA

    # Boundary conditions and Neumann heat flux (source added separately below)
    constraints, temperatures, heat_flux_base = _build_bc_tensors(
        model, n_nodes, bc_dict
    )

    # Add the volumetric source as a body load.  We always build it so
    # torch-fem's NewtonRaphsonAdjoint sees source_t as a live dependency of
    # ``model.heat_flux`` (otherwise ``eval_residual`` has no path back to source
    # and ``torch.autograd.grad`` returns None for that parameter).
    src_nodal = model.integrate_body_load(source_t[:, None])  # (n_nodes, 1)
    heat_flux_final = heat_flux_base + src_nodal  # (n_nodes, 1)

    model.constraints = constraints
    model.temperatures = temperatures
    model.heat_flux = heat_flux_final

    return model, heat_flux_base


# mosaic-intervention: backward-euler
def _transient_heat(
    model: SolidHeat, transient: dict, adjoint_checkpoints: int | None
) -> torch.Tensor:
    """Solve (M + dt K) T_new = M T_old + dt (f + q) with unit heat capacity.

    SolidHeat.time_integration uses the trapezoidal rule. Here torch-fem assembles
    both matrices once and its differentiable sparse solve handles every step.
    Autograd keeps the full graph by default. With checkpoints, uniform segments
    replace Revolve's schedule: save each segment's initial temperature and replay
    that segment once in backward, holding its intermediate states during replay.
    """
    dt = float(transient["dt"][0])
    steps = transient["steps"]
    constrained = model.constraints.ravel().nonzero().ravel()
    m = model.integrate_mass()
    k = model.k0()
    mass = model.assemble_matrix(m, constrained)
    if k.is_cuda and k.requires_grad:
        # In deterministic mode the backward through assemble_matrix fails on
        # CUDA (torch 2.5.1: expected Long but found Bool), so assemble directly
        # in COO. Mass has the same sorted pattern and the same zeros and
        # identity entries on constrained rows and columns.
        ij = mass.to_sparse_coo().indices()
        val = torch.zeros_like(mass.values())
        val.index_add_(0, model.k_map, (m + dt * k).ravel())
        val = torch.where(model.constraints.ravel()[ij].any(0), mass.values(), val)
        system = torch.sparse_coo_tensor(ij, val, mass.shape, is_coalesced=True)
    else:
        system = model.assemble_matrix(m + dt * k, constrained)
        if system.requires_grad:
            # Accumulate step gradients in COO to avoid CSR additions without MKL.
            system = system.to_sparse_coo()

    # assemble_matrix eliminates constrained columns and inserts identity rows.
    # The two mass terms on prescribed nodes cancel since g is constant in time.
    # Move K g to the load and let the identity rows carry g forward from t = 0.
    g = model.temperatures
    kg = model.assemble_rhs(k @ g[model.elements])
    load = dt * (model.heat_flux.ravel() - kg)
    load[constrained] = 0.0
    temperature = torch.zeros_like(g.ravel())
    initial = transient["initial_temperature"][: model.n_nod]
    temperature[: len(initial)] = torch.tensor(initial, dtype=_DTYPE)
    temperature[constrained] = g.ravel()[constrained]

    def advance(T: torch.Tensor, count: int) -> torch.Tensor:
        for _ in range(count):
            # torch-fem saves these settings for the transposed solve in backward.
            T = differentiable_sparse_solve(system, mass @ T + load, **_SOLVE_KWARGS)
        return T

    if adjoint_checkpoints is None or not system.requires_grad:
        return advance(temperature, steps)

    segments = min(adjoint_checkpoints, steps)
    length, extra = divmod(steps, segments)
    # In PyTorch 2.5, stopping inside the last sparse solve can keep the
    # replayed tensors alive until garbage collection. Finish the segment.
    with set_checkpoint_early_stop(False):
        for i in range(segments):
            temperature = checkpoint(
                advance, temperature, length + (i < extra), use_reentrant=False
            )
    return temperature


# mosaic-intervention-end: backward-euler


def _apply_core(inputs_dict: dict, want_grad: bool) -> dict:
    """Shared forward solver used by both ``apply`` and ``vector_jacobian_product``.

    Args:
        inputs_dict: Raw dict form of the InputSchema.
        want_grad: If True, input tensors are set up as live autograd leaves.
    """
    hm = inputs_dict["hex_mesh"]
    n_cells = int(hm["n_faces"])
    n_nodes = int(hm["n_points"])
    points_np = np.asarray(hm["points"][:n_nodes], dtype=np.float64)
    cells_np = np.asarray(hm["faces"][:n_cells], dtype=np.int64)

    # Clip before rho becomes an autograd leaf; torch.clamp would zero the
    # gradient at rho = 0 and rho = 1.
    rho_np = np.clip(np.asarray(inputs_dict["rho"][:n_cells], dtype=np.float64), 0, 1)
    source_np = np.asarray(inputs_dict["source"][:n_cells], dtype=np.float64)
    target_np = np.asarray(inputs_dict.get("target_temperature", []), dtype=np.float64)

    k_max = float(inputs_dict.get("k_max", 1.0))
    p_exp = float(inputs_dict.get("p_exp", 3.0))

    transient = inputs_dict.get("transient")
    with _DEVICE:
        rho_t = torch.as_tensor(rho_np, dtype=_DTYPE).requires_grad_(want_grad)
        source_t = torch.as_tensor(source_np, dtype=_DTYPE).requires_grad_(want_grad)
        model, f_neumann = _build_model(
            points_np,
            cells_np,
            inputs_dict["boundary_conditions"],
            rho_t,
            source_t,
            k_max,
            p_exp,
        )
        if transient is None:
            u_k, *_ = model.solve(
                differentiable_parameters=(rho_t, source_t) if want_grad else None,
                **_SOLVE_KWARGS,
            )
        else:
            u_k = _transient_heat(
                model, transient, inputs_dict.get("adjoint_checkpoints")
            )

    # Compliance C = ∮_Γ_N q_n · T dΓ = f_Neumann^T · T (boundary work only,
    # not the total internal work).  Using f_k (full internal force) would add
    # the volumetric source contribution and break agreement with the peer
    # solvers' surface-integral compliance.
    thermal_compliance = torch.inner(f_neumann.reshape(-1), u_k.reshape(-1))

    # Identification error: Σ (T_nodal - T_target)^2
    T_nodal = u_k.reshape(-1)
    if target_np.size > 0:
        target_t = torch.as_tensor(target_np, dtype=_DTYPE, device=_DEVICE)
        n = min(T_nodal.shape[0], target_t.shape[0])
        diff = T_nodal[:n] - target_t[:n]
        identification_error = torch.sum(diff * diff)
    else:
        identification_error = torch.zeros((), dtype=_DTYPE, device=_DEVICE)

    return {
        "thermal_compliance": thermal_compliance,
        "identification_error": identification_error,
        "rho_t": rho_t,
        "source_t": source_t,
    }


# ---------------------------------------------------------------------------
# Tesseract endpoints
# ---------------------------------------------------------------------------


def apply(inputs: InputSchema) -> OutputSchema:
    """Forward pass: solve heat conduction and return compliance + identification error.

    Uses torch-fem SolidHeat with SIMP-scaled IsotropicConductivity3D material.
    """
    out = _apply_core(inputs.model_dump(), want_grad=False)
    tc = out["thermal_compliance"].detach().cpu().numpy().astype(np.float32)
    ide = out["identification_error"].detach().cpu().numpy().astype(np.float32)
    return {
        "thermal_compliance": np.float32(tc),
        "identification_error": np.float32(ide),
    }


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """Differentiate both outputs together through the steady solve or time loop."""
    assert vjp_inputs <= {"rho", "source"}
    assert vjp_outputs <= {"thermal_compliance", "identification_error"}

    if not vjp_inputs:
        return {}

    inputs_dict = inputs.model_dump()
    out = _apply_core(inputs_dict, want_grad=True)

    rho_t = out["rho_t"]
    source_t = out["source_t"]

    # Build the scalar loss by summing each output against its cotangent so a
    # single backward pass yields the full VJP over whatever outputs we're asked
    # about.  Missing / zero cotangents contribute nothing.
    loss_terms: list[torch.Tensor] = []
    for key, tensor in (
        ("thermal_compliance", out["thermal_compliance"]),
        ("identification_error", out["identification_error"]),
    ):
        if key not in vjp_outputs:
            continue
        if key not in cotangent_vector:
            continue
        ct_val = cotangent_vector[key]
        ct_t = torch.as_tensor(
            np.asarray(ct_val, dtype=np.float64), dtype=_DTYPE, device=tensor.device
        )
        if ct_t.ndim == 0 and tensor.ndim == 0:
            loss_terms.append(tensor * ct_t)
        else:
            # Flatten both sides and align sizes
            t_flat = tensor.reshape(-1)
            c_flat = ct_t.reshape(-1)
            n = min(t_flat.shape[0], c_flat.shape[0])
            loss_terms.append(torch.sum(t_flat[:n] * c_flat[:n]))

    n_rho = int(np.asarray(inputs_dict["rho"]).shape[0])
    n_source = int(np.asarray(inputs_dict["source"]).shape[0])
    n_cells_active = int(inputs_dict["hex_mesh"]["n_faces"])

    result: dict[str, Any] = {}

    if not loss_terms:
        # No cotangent path — return zeros for every requested input.
        if "rho" in vjp_inputs:
            result["rho"] = np.zeros(n_rho, dtype=np.float32)
        if "source" in vjp_inputs:
            result["source"] = np.zeros(n_source, dtype=np.float32)
        return result

    loss = sum(loss_terms)

    targets: list[torch.Tensor] = []
    keys: list[str] = []
    if "rho" in vjp_inputs:
        targets.append(rho_t)
        keys.append("rho")
    if "source" in vjp_inputs:
        targets.append(source_t)
        keys.append("source")

    with rho_t.device:
        grads = torch.autograd.grad(loss, targets, allow_unused=True)

    for key, g in zip(keys, grads, strict=False):
        n_full = n_rho if key == "rho" else n_source
        arr = np.zeros(n_full, dtype=np.float32)
        if g is not None:
            g_np = g.detach().cpu().numpy().astype(np.float32)
            n_copy = min(arr.shape[0], g_np.shape[0], n_cells_active)
            arr[:n_copy] = g_np[:n_copy]
        result[key] = arr

    return result


def abstract_eval(abstract_inputs: InputSchema) -> dict:
    """Shape inference without running the solver."""
    return {
        "thermal_compliance": ShapeDType(shape=(), dtype="float32"),
        "identification_error": ShapeDType(shape=(), dtype="float32"),
    }
