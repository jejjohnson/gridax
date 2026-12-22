"""What the divergence of the viscous stress conserves and dissipates.

On 3 x 3 cells, periodic for the harmonic form and between walls for the
biharmonic one. The viscosity is a free field where the claim allows one. Where
``lx`` is not free the cells are 1 wide, which only picks the unit of length, and
where ``ly`` is not free either they are 1 x 2.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp

from tests.proofs._cells import box, claim, without_barrier, wrapped


LENGTHS = ("lx", "ly")
FLOW = {"u": (3, 3), "v": (3, 3), "nu": (3, 3), "lx": (), "ly": ()}


def periodic_stress(u, v, nu, lx, ly):
    """The tendencies of a flow on the periodic box, zero on the ghost ring."""
    u, v, nu = wrapped(u), wrapped(v), wrapped(nu)
    return gridax.stress_divergence(u, v, nu, box(u, lx, ly), wall="open")


@claim({**FLOW, "a": (), "b": ()}, positive=LENGTHS)
def stress_momentum(u, v, nu, lx, ly, a, b):
    """∑ (a du + b dv) = 0 for any a and b: the stress makes no momentum."""
    du, dv = periodic_stress(u, v, nu, lx, ly)
    return jnp.sum(a * du + b * dv)


@claim({"u": ()}, false=True)
def stress_momentum_between_walls(u):
    """False: a wall takes the momentum of a jet that blows on it from one face."""
    u = jnp.zeros((5, 5)).at[2, 1].set(u)
    du, _ = gridax.stress_divergence(u, 0.0 * u, 1.0, box(u, 3.0, 3.0))
    return jnp.sum(du)


@claim(FLOW, positive=LENGTHS)
def stress_energy(u, v, nu, lx, ly):
    """∑ (u du + v dv) = -∑ ν D_T² - ∑ ν‾ D_S², which is ≤ 0 for ν ≥ 0."""
    du, dv = periodic_stress(u, v, nu, lx, ly)
    u, v, nu = wrapped(u), wrapped(v), wrapped(nu)
    grid = box(u, lx, ly)
    tension, shear = gridax.tensor_strain(u, v, grid), gridax.shear_strain(u, v, grid)
    at_x = gridax.interpolate(nu, grid, src="T", dst="X")
    return jnp.sum(u * du + v * dv + nu * tension**2 + at_x * shear**2)


@claim(
    {"a": (), "b": (), "c": (), "d": (), "nu": (4, 4), "ly": (), "w": (2,)},
    positive=("ly",),
)
def stress_of_motion_without_strain(a, b, c, d, nu, ly, w):
    """No stress for a translation, a rigid rotation and a uniform expansion."""
    grid = box(nu, 2.0, ly)

    def x(at):
        return jnp.broadcast_to(grid.coords("x", at=at), nu.shape)

    def y(at):
        return jnp.broadcast_to(grid.coords("y", at=at)[:, None], nu.shape)

    u, v = a + c * x("U") - d * y("U"), b + c * y("V") + d * x("V")
    du, dv = gridax.stress_divergence(u, v, nu, grid, wall="open")
    return w[0] * du[1, 1] + w[1] * dv[1, 1]


@claim({"u": (4, 4), "v": (4, 4), "nu": (), "lx": (), "ly": ()}, positive=LENGTHS)
def stress_of_a_constant_viscosity(u, v, nu, lx, ly):
    """du = ν ∇²u for a constant ν, in a flow with divergence too."""
    grid = box(u, lx, ly)
    du, _ = gridax.stress_divergence(u, v, nu, grid, wall="open")
    d2x = (u[1, 2] - 2.0 * u[1, 1] + u[1, 0]) / grid.spacing("x") ** 2
    d2y = (u[2, 1] - 2.0 * u[1, 1] + u[0, 1]) / grid.spacing("y") ** 2
    return du[1, 1] - nu * (d2x + d2y)


@claim({"u": (3, 3), "v": (3, 3), "nu": ()})
def biharmonic_stress_energy(u, v, nu):
    """∑ (u du + v dv) = -ν₄ ∑ |∇·(2E)|² between walls: it never adds energy."""
    u, v = jnp.pad(u, 1), jnp.pad(v, 1)
    grid = box(u, 3.0, 6.0)
    a, b = gridax.stress_divergence(u, v, 1.0, grid)
    with without_barrier():
        du, dv = gridax.biharmonic_stress_divergence(u, v, nu, grid)
    return jnp.sum(u * du + v * dv + nu * (a**2 + b**2))
