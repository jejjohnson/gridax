"""Flux-form advection changes the total only by what crosses the walls: 6 cells, 1-D."""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
from gridax.schemes import WENO, Upwind

from tests.proofs._cells import claim


# Six interior cells and a ghost cell on each side; u[0] and u[6] are the walls.
SHAPES = {"q": (8,), "u": (8,), "length": ()}


def total(q, u, length, scheme, **walls):
    """∑ -δₓ(F) Δx, the rate of change of the tracer's total."""
    grid = gridax.CartesianCGrid1D(Nx=8, Lx=length)
    return grid.spacing("x") * jnp.sum(
        gridax.advect(q, u, None, grid, scheme=scheme, **walls)
    )


def through_walls(q, u):
    """F[½] - F[6½], the upwind flux in at the west wall less that out at the east."""
    west = jnp.where(u[0] >= 0.0, q[0], q[1])
    east = jnp.where(u[6] >= 0.0, q[6], q[7])
    return west * u[0] - east * u[6]


def shut(u):
    """The velocity with no flow at the two walls."""
    return u.at[0].set(0.0).at[6].set(0.0)


@claim(SHAPES, positive=("length",))
def advection_open_walls(q, u, length):
    """The total changes by what crosses the walls, and by nothing else."""
    change = total(q, u, length, Upwind(1), wall="open")
    return change - through_walls(q, u)


@claim(SHAPES, positive=("length",))
def advection_shut_walls(q, u, length):
    """With no flow at the walls, the total stays."""
    return total(q, shut(u), length, Upwind(1), bc=gridax.BC.no_flux("x"))


@claim(SHAPES, positive=("length",))
def advection_periodic(q, u, length):
    """On a periodic domain, the total stays."""
    return total(q, u, length, Upwind(1), bc=gridax.BC.periodic("x"))


@claim(SHAPES, positive=("length",))
def advection_periodic_weno3(q, u, length):
    """The same, for a non-linear reconstruction."""
    return total(q, u, length, WENO(3), bc=gridax.BC.periodic("x"))


@claim(SHAPES, positive=("length",), false=True)
def advection_open_walls_keep_the_total(q, u, length):
    """False: with flow through the walls, the total changes."""
    return total(q, u, length, Upwind(1), wall="open")
