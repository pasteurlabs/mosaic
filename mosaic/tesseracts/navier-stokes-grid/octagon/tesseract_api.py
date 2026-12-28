# SPDX-License-Identifier: Apache-2.0
"""Octagon: periodic, two-dimensional pseudospectral Navier–Stokes."""

from typing import Any

import jax
from mosaic_shared.problems.navier_stokes_grid import InputSchema as CanonicalInput
from mosaic_shared.problems.navier_stokes_grid import OutputSchema as CanonicalOutput
from mosaic_shared.problems.navier_stokes_grid.channel import check_periodic
from mosaic_shared.schema_types import make_differentiable
from octagon import solve
from pydantic import model_validator
from tesseract_core.runtime.jax_recipes import jax_vjp


class InputSchema(make_differentiable(CanonicalInput, ["v0", "viscosity", "dt"])):
    """Periodic 2-D velocity on a square grid."""

    @model_validator(mode="after")
    def _check_box(self) -> "InputSchema":
        check_periodic(self, "octagon")
        n = self.v0.shape[0]
        if tuple(self.v0.shape) != (n, n, 1, 2) or self.steps < 1:
            raise ValueError("Octagon needs a square 2-D grid and positive step count")
        return self


class OutputSchema(make_differentiable(CanonicalOutput, ["result"])):
    """Final velocity and optional snapshots."""


_forward = jax.jit(solve, static_argnames=("steps", "snapshot_every", "domain_extent"))


def apply(inputs: InputSchema) -> dict[str, Any]:
    """Run without resetting history at snapshot boundaries."""
    return _forward(
        **inputs.model_dump(
            exclude={"boundary_conditions", "obstacle", "inflow_profile"}
        )
    )


def _final(inputs: dict) -> dict:
    return {"result": solve(**{**inputs, "snapshot_every": None})["result"]}


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, Any]:
    """Differentiate the discrete trajectory using JAX reverse mode."""
    if not vjp_inputs:
        return {}
    return jax_vjp(_final, inputs, vjp_inputs, vjp_outputs, cotangent_vector)


def abstract_eval(abstract_inputs: InputSchema) -> dict[str, Any]:
    """Report canonical grid and time dimensions without tracing the solver."""
    data = abstract_inputs.model_dump()
    x = data["v0"]
    shape = tuple(x["shape"] if isinstance(x, dict) else x.shape)
    output = {"result": {"shape": shape, "dtype": "float32"}}
    if (every := data["snapshot_every"]) is not None:
        output["snapshots"] = {
            "shape": (data["steps"] // every, *shape),
            "dtype": "float32",
        }
    return output
