# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the thermal-transient references.

The discrete references reduce the 3D scheme to a 1D eigenproblem by
separation of variables. These tests check that reduction against a direct
solve of the 3D scheme: trilinear hexahedra assembled by Gauss quadrature,
T = 0 at x = 0, backward Euler with dense solves.
"""

from __future__ import annotations

import numpy as np
import pytest

from mosaic.benchmarks.problems.thermal_transient.references import (
    conductivity,
    continuum_output,
    default_t_end,
    discrete_dloss_drho_uniform,
    discrete_output,
    eigenmode,
)

_LX, _LY = 2.0, 1.0


def _hex8_matrices(nx: int, ny: int, nz: int, Lz: float, k=None):
    """Global stiffness and mass of a structured Q1 hex mesh.

    ``k`` is the conductivity per cell (x fastest, then y, then z); unit if None.
    """
    h = np.array([_LX / nx, _LY / ny, Lz / nz])
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    corners = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    s = 2.0 * corners - 1.0  # reference corners in {-1, 1}^3
    Ke, Me = np.zeros((8, 8)), np.zeros((8, 8))
    for xi in g:
        for eta in g:
            for zeta in g:
                q = np.array([xi, eta, zeta])
                N = np.prod(1.0 + s * q, axis=1) / 8.0
                dN = np.empty((8, 3))
                for d in range(3):
                    other = [e for e in range(3) if e != d]
                    dN[:, d] = (
                        s[:, d] * np.prod(1.0 + s[:, other] * q[other], axis=1) / 8.0
                    )
                dN = dN * (2.0 / h)  # d/dx = (2/h) d/dxi
                w = np.prod(h) / 8.0  # Jacobian determinant, unit Gauss weights
                Ke += w * dN @ dN.T
                Me += w * np.outer(N, N)

    def nid(ix, iy, iz):
        return iz * (nx + 1) * (ny + 1) + iy * (nx + 1) + ix

    n = (nx + 1) * (ny + 1) * (nz + 1)
    K, M = np.zeros((n, n)), np.zeros((n, n))
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                dofs = [
                    nid(ix + int(c[0]), iy + int(c[1]), iz + int(c[2])) for c in corners
                ]
                ke = 1.0 if k is None else k[(iz * ny + iy) * nx + ix]
                K[np.ix_(dofs, dofs)] += ke * Ke
                M[np.ix_(dofs, dofs)] += Me
    x = np.tile(np.linspace(0.0, _LX, nx + 1), (ny + 1) * (nz + 1))
    return K, M, x


def _direct_J(nx, ny, nz, rho_0, steps, t_end):
    K, M, x = _hex8_matrices(nx, ny, nz, Lz=_LX / nx)
    free = x > 1e-12
    A = M + (t_end / steps) * conductivity(rho_0) * K
    Aff, Mff = A[np.ix_(free, free)], M[np.ix_(free, free)]
    T = eigenmode(x, _LX).astype(np.float64)[free]
    for _ in range(steps):
        T = np.linalg.solve(Aff, Mff @ T)
    return float(T @ T)  # nodal sum of T^2; the x = 0 nodes are zero


@pytest.mark.parametrize("nx,ny,nz", [(4, 2, 1), (8, 3, 2)], ids=str)
@pytest.mark.parametrize("steps", [1, 7, 40])
def test_discrete_output_matches_a_direct_3d_solve(nx, ny, nz, steps):
    t = default_t_end(_LX, 0.5)
    J = discrete_output(None, t, nx=nx, ny=ny, nz=nz, Lx=_LX, rho_0=0.5, steps=steps)
    assert float(J) == pytest.approx(_direct_J(nx, ny, nz, 0.5, steps, t), rel=1e-12)


@pytest.mark.parametrize("steps", [1, 7, 40])
def test_dloss_drho_matches_central_differences_of_the_direct_solve(steps):
    nx, ny, nz, rho_0, eps = 4, 2, 1, 0.5, 1e-5
    t = default_t_end(_LX, rho_0)  # held fixed: only the conductivity moves

    def loss(r):
        return _direct_J(nx, ny, nz, r, steps, t) ** 2

    fd = (loss(rho_0 + eps) - loss(rho_0 - eps)) / (2 * eps)
    exact = discrete_dloss_drho_uniform(
        None, t, nx=nx, ny=ny, nz=nz, Lx=_LX, rho_0=rho_0, steps=steps
    )
    assert exact == pytest.approx(fd, rel=1e-7)


def test_discrete_temperature_matches_a_direct_3d_solve_for_any_density():
    """The sparse solver behind the recovery target, on the mesh the solvers get."""
    from mosaic.benchmarks.problems.shared.mesh import hex_mesh_arrays
    from mosaic.benchmarks.problems.thermal_transient.references import (
        discrete_temperature,
    )

    nx, ny, nz, Lz, dt, steps = 6, 3, 2, 0.5, 0.3, 7
    rho = np.random.default_rng(0).uniform(0.05, 1.0, nx * ny * nz)
    K, M, x = _hex8_matrices(nx, ny, nz, Lz, k=[conductivity(r) for r in rho])
    free = x > 1e-12
    A, Mf = (M + dt * K)[np.ix_(free, free)], M[np.ix_(free, free)]
    T = eigenmode(x, _LX).astype(np.float64)[free]
    for _ in range(steps):
        T = np.linalg.solve(A, Mf @ T)
    expected = np.zeros(len(x))
    expected[free] = T

    points, cells = hex_mesh_arrays(nx, ny, nz, _LX, _LY, Lz)
    got = discrete_temperature(
        rho, points, cells, eigenmode(points[:, 0], _LX), dt, steps
    )
    # float32 node coordinates on the mesh side
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-9)


def test_recovery_target_is_the_final_temperature_of_the_true_density():
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.thermal_mesh.ics import _two_gaussians
    from mosaic.benchmarks.problems.thermal_transient.references import (
        discrete_temperature,
    )

    problem = get_config("thermal-transient")
    phys = {"nz": 1, "Lx": _LX, "Ly": _LY, "nx": 8, "ny": 4, "steps": 5}
    ic = problem.make_ic["uniform"](rho_0=0.5, **phys)
    plain = problem.make_inputs("JAX-FEM", ic, **phys)
    inputs = problem.make_inputs(
        "JAX-FEM", ic, target_rho_from_two_gaussians=True, **phys
    )
    assert not np.any(plain["target_temperature"])

    mesh = inputs["hex_mesh"]
    points = np.asarray(mesh["points"])
    target = inputs["target_temperature"]
    assert target.dtype == np.float32 and target.shape == (len(points),)
    assert not np.any(target[points[:, 0] == 0])

    transient = inputs["transient"]
    expected = discrete_temperature(
        np.clip(_two_gaussians(**phys), 0.0, 1.0),
        points,
        np.asarray(mesh["faces"]),
        transient["initial_temperature"],
        float(transient["dt"][0]),
        5,
    )
    np.testing.assert_allclose(target, expected, rtol=1e-6, atol=1e-9)
    # the true density is far from uniform, so the target is not the uniform answer
    uniform = discrete_temperature(
        np.full(len(mesh["faces"]), 0.5),
        points,
        np.asarray(mesh["faces"]),
        transient["initial_temperature"],
        float(transient["dt"][0]),
        5,
    )
    assert np.linalg.norm(target - uniform) > 0.1 * np.linalg.norm(uniform)

    # the target solve has no flux, so a flux would give an unreachable target
    with pytest.raises(ValueError, match="no heat flux"):
        problem.make_inputs(
            "JAX-FEM", ic, target_rho_from_two_gaussians=True, Q_total=1.0, **phys
        )


def test_discrete_output_converges_to_the_continuum_one():
    t = default_t_end(_LX, 0.5)
    errs = []
    for nx in (8, 16, 32):
        d = float(discrete_output(None, t, nx=nx, Lx=_LX, rho_0=0.5, steps=4000))
        c = float(continuum_output(None, t, nx=nx, Lx=_LX, rho_0=0.5))
        errs.append(abs(d / c - 1))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-3


def _transient(dt: float = 0.1, steps: int = 10, n: int = 5) -> dict:
    return {
        "initial_temperature": np.zeros(n, dtype=np.float32),
        "dt": np.array([dt], dtype=np.float32),
        "steps": steps,
    }


def test_thermal_mesh_inputs_are_steady_unless_transient_is_given():
    from mosaic.mosaic_shared.problems.thermal_mesh import (
        InputSchema,
        TransientSettings,
        make_default_inputs,
    )

    inputs = make_default_inputs(nx=2, ny=1, nz=1)
    assert InputSchema.model_validate(inputs).transient is None

    n_nodes = len(inputs["hex_mesh"]["points"])
    parsed = InputSchema.model_validate(
        {**inputs, "transient": _transient(n=n_nodes)}
    ).transient
    assert isinstance(parsed, TransientSettings)
    assert parsed.steps == 10
    assert float(parsed.dt[0]) == pytest.approx(0.1)


def test_transient_inputs_need_positive_dt():
    from mosaic.mosaic_shared.problems.thermal_mesh import TransientSettings

    TransientSettings(**_transient())
    for dt in (0.0, -0.1):
        with pytest.raises(ValueError, match="positive dt"):
            TransientSettings(**_transient(dt=dt))
    with pytest.raises(ValueError):
        TransientSettings(**_transient(steps=0))  # steps >= 1; None is the steady case

    # abstract_eval (used by tesseract-jax on every call) validates shapes, not values.
    from tesseract_core.runtime.schema_generation import create_abstract_eval_schema

    from mosaic.mosaic_shared.problems.thermal_mesh import OutputSchema

    abstract_inputs, _ = create_abstract_eval_schema(TransientSettings, OutputSchema)
    abstract_inputs.model_validate(
        {
            "inputs": {
                "initial_temperature": {"shape": [5], "dtype": "float32"},
                "dt": {"shape": [1], "dtype": "float32"},
                "steps": 10,
            }
        }
    )


def test_end_time_reads_the_nested_or_flat_time_settings():
    from mosaic.benchmarks.core.utils import end_time

    assert end_time({"transient": _transient(dt=0.25, steps=8)}) == pytest.approx(2.0)
    assert end_time({"dt": np.array([0.5]), "steps": 4}) == pytest.approx(2.0)
    assert end_time(
        {"transient": None, "dt": np.array([0.5]), "steps": 4}
    ) == pytest.approx(2.0)


def test_harness_inputs_validate_against_the_solver_schema():
    """What make_inputs builds is what the solvers' input schema accepts, and the
    analytic reference reads the same end time back, so neither side can drift."""
    from tesseract_core.runtime.schema_generation import create_apply_schema

    from mosaic.benchmarks.core.utils import end_time
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared.forward import _analytic_reference
    from mosaic.mosaic_shared.problems.thermal_mesh import InputSchema, OutputSchema
    from mosaic.mosaic_shared.schema_types import make_differentiable

    problem = get_config("thermal-transient")
    phys = {"nz": 1, "Lx": 2.0, "Ly": 1.0, "rho_0": 0.5, "nx": 8, "steps": 5}
    ic = problem.make_ic["uniform"](**phys)
    # Built as JAX-FEM only because it has no input_overrides, so the canonical
    # schema fits; JAX-FEM's own schema rejects transient, the canonical one doesn't.
    inputs = problem.make_inputs("JAX-FEM", ic, **phys)

    apply_schema, _ = create_apply_schema(
        make_differentiable(InputSchema, ["rho", "source"]), OutputSchema
    )
    validated = apply_schema.model_validate({"inputs": inputs}).inputs
    assert validated.transient.steps == 5
    assert end_time(inputs) == pytest.approx(default_t_end(2.0, 0.5), rel=1e-6)

    ref = _analytic_reference(
        ic_name="uniform",
        seed=0,
        phys=phys,
        val=5,
        sweep_key="steps",
        analytic_params={"nx", "ny", "nz", "Lx", "rho_0", "steps"},
        make_ic=problem.make_ic,
        make_inputs=problem.make_inputs,
        domain_extent=2.0,
        analytic=discrete_output,
        solver_name_for_inputs="JAX-FEM",
    )
    expected = discrete_output(
        None, default_t_end(2.0, 0.5), nx=8, nz=1, Lx=2.0, rho_0=0.5, steps=5
    )
    assert float(ref) == pytest.approx(float(expected), rel=1e-6)


def test_analytic_param_check_reads_the_transient_end_time(monkeypatch):
    """The gradient kernel reads the end time from the nested block too."""
    import jax.numpy as jnp

    from mosaic.benchmarks.core.experiment import KernelContext
    from mosaic.benchmarks.core.utils import end_time
    from mosaic.benchmarks.problems import get_config
    from mosaic.benchmarks.problems.shared import gradient

    problem = get_config("thermal-transient")
    phys = {"nz": 1, "Lx": 2.0, "Ly": 1.0, "rho_0": 0.5, "nx": 8, "steps": 5}
    ic = problem.make_ic["uniform"](**phys)
    monkeypatch.setattr(
        gradient,
        "apply_tesseract",
        lambda _t, inputs: {"identification_error": jnp.sum(inputs["rho"])},
    )
    ctx = KernelContext(
        name="JAX-FEM",
        cfg=None,
        ic=ic,
        phys=phys,
        sweep_key="steps",
        sweep_value=5,
        ic_key="rho",
        output_key="identification_error",
        make_inputs=problem.make_inputs,
        domain_extent=2.0,
        run={"wrt": "rho", "reference": discrete_dloss_drho_uniform},
    )
    metrics = gradient.analytic_param_check(None, ctx)["metrics"]
    t_end = end_time(problem.make_inputs("JAX-FEM", ic, **phys))
    expected = discrete_dloss_drho_uniform(
        np.asarray(ic, dtype=np.float64),
        t=t_end,
        nx=8,
        nz=1,
        Lx=2.0,
        rho_0=0.5,
        steps=5,
    )
    assert metrics["valid"] is True
    assert metrics["reference"] == pytest.approx(float(expected))
