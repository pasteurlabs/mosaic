# SPDX-License-Identifier: Apache-2.0
"""Periodic 2-D flow on alternating, diagonally shifted Fourier grids."""

import jax
import jax.numpy as jnp


def solve(
    v0: jax.Array,
    viscosity: jax.Array,
    dt: jax.Array,
    steps: int,
    domain_extent: float,
    forcing: jax.Array | None = None,
    linear_drag: jax.Array | None = None,
    snapshot_every: int | None = None,
    **_: object,
) -> dict[str, jax.Array]:
    """Advance two half steps per dt, keeping the multistep history across snapshots."""
    n = v0.shape[0]
    if v0.shape != (n, n, 1, 2) or steps < 1:
        raise ValueError("Octagon requires a square 2-D grid and positive step count")
    h = dt[0] * 0.5
    k = jnp.arange(n)
    i = jnp.where(k <= n // 2, k, k - n)[:, None]
    j = k[None, : n // 2 + 1]
    # Exclude Nyquist lines and double wraps. A single wrap changes sign
    # between the two quarter-cell shifts, at a fixed input field.
    # mosaic-intervention: phase-quadrature
    keep = (2 * jnp.maximum(abs(i), j) < n) & (3 * (abs(i) + j) < 2 * n)
    x, y = i * (2 * jnp.pi / domain_extent), j * (2 * jnp.pi / domain_extent)
    q = x * x + y * y
    iq = keep / jnp.where(q == 0, 1.0, q)
    phase = jnp.exp((0.5j * jnp.pi / n) * (i + j))
    # mosaic-intervention-end: phase-quadrature
    drag = 0.0 if linear_drag is None else linear_drag[0]
    decay = viscosity[0] * q + drag

    # The real and imaginary parts of the zero mode carry mean velocity.
    def curl(v: jax.Array):
        a, b = jnp.fft.rfft2(jnp.moveaxis(v[:, :, 0, :], -1, 0))
        w = 1j * (x * b - y * a) * keep
        return w.at[0, 0].set(a[0, 0].real + 1j * b[0, 0].real)

    def velocity(w: jax.Array, shift: jax.Array | float):
        z = 1j * shift * w * iq
        u = (y * z).at[0, 0].set(w[0, 0].real)
        v = (-x * z).at[0, 0].set(w[0, 0].imag)
        return jnp.fft.irfft2(jnp.stack((u, v)), s=(n, n))

    def advect(w: jax.Array, shift: jax.Array):
        u, v = velocity(w, shift)
        a, b = jnp.fft.rfft2(jnp.stack((u * u - v * v, u * v)))
        return keep * ((x * x - y * y) * b - x * y * a) * jnp.conj(shift)

    force = 0.0 if forcing is None else curl(forcing)

    def factors(t: jax.Array):
        delta = jnp.expm1(-t * decay)
        # Removable singularity of the constant-force integral at zero drag.
        z = t * decay
        small = abs(z) < 1.0e-3
        phi = jnp.where(
            small,
            1 - z / 2 + z * z / 6 - z * z * z / 24,
            -delta / jnp.where(small, 1.0, z),
        )
        return delta, t * phi * force

    delta, load = factors(h)
    half, midload = factors(h / 2)
    e = 1 + delta
    r = 1 + half
    # Integrating factor formula. The explicit coefficients
    # have a zero at -1 to suppress alternating quadrature errors.
    a = (44, 233, -212, -14, 205)
    b = (4622, -921, -1087, 4293, -163)

    def substep(state: tuple, _: None):
        idx, w, old = state
        shift = jnp.where(idx % 2 == 0, phase, jnp.conj(phase))
        g = advect(w, shift)

        def startup():
            def both(v: jax.Array):
                return (advect(v, phase) + advect(v, jnp.conj(phase))) * 0.5

            mid = w + (half * w + midload)
            end = w + (delta * w + load)
            g1 = (g + advect(w, jnp.conj(shift))) * 0.5
            g2 = both(mid + (h / 2) * r * g1)
            g3 = both(mid + (h / 2) * g2)
            g4 = both(end + h * r * g3)
            return end + (h / 6) * (e * g1 + 2 * r * (g2 + g3) + g4)

        def advance():
            # Horner form in the affine linear propagator; sum(a)/256 = 1.
            history = ((w, g), *old)
            acc = 0.0
            for lag in range(4, -1, -1):
                u, v = history[lag]
                acc = acc + (a[lag] / 256) * u + (b[lag] / 2048) * h * v
                acc = acc + (delta * acc + (sum(a[lag:]) / 256) * load)
            return acc

        new = jax.lax.cond(idx < 4, startup, advance)
        return (idx + 1, new, ((w, g), *old[:3])), None

    w = curl(v0)
    zero = jnp.zeros_like(w)
    state = (0, w, ((zero, zero),) * 4)
    every = steps if snapshot_every is None else snapshot_every

    def chunk(carry: tuple, _: None):
        carry, _ = jax.lax.scan(substep, carry, None, length=2 * every)
        out = jnp.moveaxis(velocity(carry[1], 1.0), 0, -1)[:, :, None, :]
        return carry, out

    _, frames = jax.lax.scan(chunk, state, None, length=steps // every)
    result = {"result": frames[-1]}
    if snapshot_every is not None:
        result["snapshots"] = frames
    return result
