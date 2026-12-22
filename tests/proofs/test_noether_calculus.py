"""The identities of the discrete vector calculus, on 1 x 1 to 3 x 3 cells.

An identity at one cell or corner holds at all of them: the grid is uniform, so
every cell has the same stencil. The other claims are sums over a whole box.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
import numpy as np

from tests.proofs._cells import box, claim, wrapped


LENGTHS = ("lx", "ly")
FIELD = {"f": (4, 4), "lx": (), "ly": ()}
PERIODIC = {"h": (3, 3), "u": (3, 3), "v": (3, 3), "lx": (), "ly": ()}

# A basin of eight wet cells around an island.
WET = np.zeros((5, 5), dtype=bool)
WET[1:-1, 1:-1] = True
WET[2, 2] = False
BASIN = gridax.Mask2D.from_mask(WET)


@claim(FIELD, positive=LENGTHS)
def streamfunction_divergence(f, lx, ly):
    """∇·(∇⊥ψ) = 0 at a cell, for ψ at the corners."""
    grid = box(f, lx, ly)
    return gridax.divergence(*gridax.grad_perp(f, grid), grid)[2, 2]


@claim(FIELD, positive=LENGTHS)
def streamfunction_at_t_divergence(f, lx, ly):
    """∇·(∇⊥ψ) = 0 at a cell, for ψ at the cell centres."""
    grid = box(f, lx, ly)
    return gridax.divergence(*gridax.grad_perp(f, grid, at="T"), grid)[2, 2]


@claim(FIELD, positive=LENGTHS)
def gradient_curl(f, lx, ly):
    """∇×(∇f) = 0 at a corner."""
    grid = box(f, lx, ly)
    return gridax.curl(*gridax.gradient(f, grid), grid)[1, 1]


@claim(FIELD, positive=LENGTHS)
def laplacian_is_divergence_of_gradient(f, lx, ly):
    """∇²f = ∇·(∇f) at a cell."""
    grid = box(f, lx, ly)
    flux = gridax.gradient(f, grid)
    return (gridax.laplacian(f, grid) - gridax.divergence(*flux, grid))[2, 2]


@claim(PERIODIC, positive=LENGTHS)
def summation_by_parts(h, u, v, lx, ly):
    """∑ h ∇·u = -∑ u·∇h on a periodic box: the gradient is minus the adjoint."""
    h, u, v = wrapped(h), wrapped(u), wrapped(v)
    grid = box(h, lx, ly)
    dx, dy = gridax.gradient(h, grid)
    return jnp.sum(h * gridax.divergence(u, v, grid)) + jnp.sum(u * dx + v * dy)


@claim(PERIODIC, positive=LENGTHS)
def summation_by_parts_around_an_island(h, u, v, lx, ly):
    """∑ h ∇·u = -∑ u·∇h between coasts, whatever the island holds."""
    h, u, v = jnp.pad(h, 1), jnp.pad(u, 1), jnp.pad(v, 1)
    grid = box(h, lx, ly)
    dx, dy = gridax.gradient(h, grid, mask=BASIN)
    div = gridax.divergence(u, v, grid, mask=BASIN)
    return jnp.sum(h * div) + jnp.sum(u * dx + v * dy)


@claim({"u": (4, 4), "v": (4, 4), "lx": (), "ly": ()}, positive=LENGTHS)
def divergence_theorem(u, v, lx, ly):
    """∑ ∇·u ΔxΔy is the flow out through the walls."""
    grid = box(u, lx, ly)
    dx, dy = grid.spacing("x"), grid.spacing("y")
    out = dy * jnp.sum(u[1:3, 2] - u[1:3, 0]) + dx * jnp.sum(v[2, 1:3] - v[0, 1:3])
    return dx * dy * jnp.sum(gridax.divergence(u, v, grid)) - out


@claim({"f": (3, 3), "g": (3, 3), "lx": (), "ly": ()}, positive=LENGTHS)
def laplacian_symmetry_around_an_island(f, g, lx, ly):
    """∑ g ∇²f = ∑ f ∇²g over the wet cells: no gradient crosses a coast."""
    f, g = jnp.pad(f, 1, mode="edge"), jnp.pad(g, 1, mode="edge")
    grid = box(f, lx, ly)
    ours = g * gridax.laplacian(f, grid, mask=BASIN)
    return jnp.sum(ours - f * gridax.laplacian(g, grid, mask=BASIN))


@claim({"u": (3, 3), "v": (3, 3), "lx": (), "ly": ()}, positive=LENGTHS)
def strain_and_rotation(u, v, lx, ly):
    """∑ D_T² + ∑ D_S² = ∑ (∇·u)² + ∑ ζ² on a periodic box."""
    u, v = wrapped(u), wrapped(v)
    grid = box(u, lx, ly)
    strain = (gridax.tensor_strain(u, v, grid), gridax.shear_strain(u, v, grid))
    others = (gridax.divergence(u, v, grid), gridax.curl(u, v, grid))
    return sum(jnp.sum(x**2) for x in strain) - sum(jnp.sum(x**2) for x in others)


@claim(FIELD, positive=LENGTHS, false=True)
def gradient_divergence(f, lx, ly):
    """False: a gradient has no curl, but it has a divergence."""
    grid = box(f, lx, ly)
    return gridax.divergence(*gridax.gradient(f, grid), grid)[2, 2]
