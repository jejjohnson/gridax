"""The Arakawa Jacobian's three sums vanish on a periodic box of 3 x 3 cells."""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp

from tests.proofs._cells import claim


SHAPES = {"a": (3, 3), "b": (3, 3), "lx": (), "ly": ()}
LENGTHS = ("lx", "ly")


def jacobian(a, b, lx, ly):
    """J(a, b) on the interior, [3, 3], with a periodic ghost ring."""
    grid = gridax.CartesianCGrid2D(Nx=5, Ny=5, Lx=lx, Ly=ly)
    a, b = jnp.pad(a, 1, mode="wrap"), jnp.pad(b, 1, mode="wrap")
    return gridax.arakawa_jacobian(a, b, grid)[1:-1, 1:-1]


@claim(SHAPES, positive=LENGTHS)
def jacobian_total(a, b, lx, ly):
    """∑ J(a, b) = 0"""
    return jnp.sum(jacobian(a, b, lx, ly))


@claim(SHAPES, positive=LENGTHS)
def jacobian_first(a, b, lx, ly):
    """∑ a J(a, b) = 0: the energy, if a is the streamfunction."""
    return jnp.sum(a * jacobian(a, b, lx, ly))


@claim(SHAPES, positive=LENGTHS)
def jacobian_second(a, b, lx, ly):
    """∑ b J(a, b) = 0: the enstrophy, if b is the vorticity."""
    return jnp.sum(b * jacobian(a, b, lx, ly))


@claim(SHAPES, positive=LENGTHS, false=True)
def jacobian_third_moment(a, b, lx, ly):
    """False: the scheme does not conserve ∑ a² J(a, b)."""
    return jnp.sum(a**2 * jacobian(a, b, lx, ly))
