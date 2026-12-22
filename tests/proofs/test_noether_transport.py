"""Budgets and bounds of advection and diffusion with coasts, in 2-D and along the vertical.

The basin has 3 x 3 cells with a dry one in the middle, and the column has 2
or 4 levels. The tracer and the diffusivity are free on land too.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
import numpy as np
from gridax.schemes import WENO, Centred, Upwind

from tests.proofs._cells import box, claim, without_barrier, wrapped


LENGTHS = ("lx", "ly")
WALLS = gridax.BC.no_flux()

# A basin of eight wet cells around an island.
WET = np.zeros((5, 5), dtype=bool)
WET[1:-1, 1:-1] = True
WET[2, 2] = False
BASIN = gridax.Mask2D.from_mask(WET)


@claim({"q": (5, 5), "u": (5, 5), "v": (5, 5), "lx": (), "ly": ()}, positive=LENGTHS)
def advection_around_an_island(q, u, v, lx, ly):
    """∑ -∇·(q u) = 0 over the wet cells: no flux crosses a coast."""
    grid = box(q, lx, ly)
    u, v = u.at[:, 0].set(0.0), v.at[0].set(0.0)  # solid walls, west and south
    return jnp.sum(gridax.advect(q, u, v, grid, scheme=Upwind(1), mask=BASIN, bc=WALLS))


@claim({"q": (5, 5), "land": (), "u": (5, 5), "v": (5, 5), "w": (5, 5)})
def advection_ignores_land(q, land, u, v, w):
    """The tendency of every wet cell is the same for any tracer on land."""

    def tendency(q):
        return gridax.advect(
            q, u, v, box(q, 3.0, 3.0), scheme=Upwind(1), mask=BASIN, bc=WALLS
        )

    return jnp.sum(w * (tendency(q) - tendency(q.at[2, 2].add(land))))


@claim({"f": (5, 5), "k": (5, 5), "land": (2,), "w": (5, 5)})
def diffusion_ignores_land(f, k, land, w):
    """The same for diffusion, with any tracer and diffusivity on land."""

    def tendency(f, k):
        return gridax.diffuse(f, box(f, 3.0, 3.0), kappa=k, mask=BASIN)

    there = f.at[2, 2].add(land[0]), k.at[2, 2].add(land[1])
    return jnp.sum(w * (tendency(f, k) - tendency(*there)))


@claim({"q": (4,), "u": (4,), "dt": (), "lx": ()}, positive=("lx",))
def upwind_step_is_a_mean(q, u, dt, lx):
    """A step of first-order upwinding is a combination of three cells.

    ``q + dt ∂ₜq = (1 - out) q + in₋ q₋ + in₊ q₊`` with ``in, out ≥ 0``. So a
    positive tracer stays positive as long as a cell holds its outflow, ``out ≤ 1``.
    """
    grid = gridax.CartesianCGrid1D(Nx=4, Lx=lx)
    step = q + dt * gridax.advect(q, u, None, grid, scheme=Upwind(1), wall="open")
    west, east = u[0] * dt / grid.spacing("x"), u[1] * dt / grid.spacing("x")
    into, out = jnp.where(u >= 0.0, 1.0, 0.0), jnp.where(u >= 0.0, 0.0, 1.0)
    leaves = east * into[1] - west * out[0]
    return step[1] - (
        (1.0 - leaves) * q[1] + west * into[0] * q[0] - east * out[1] * q[2]
    )


@claim(
    {"q": (2,), "d": (2,), "a": ()},
    positive=("d0", "d1"),
    never_positive=True,
)
def rusanov_flux_is_monotone(q, d, a):
    """F(q₋, q₊) ≤ F(q₋ + d₀, q₊ - d₁): it rises with the left cell (by hand).

    And it falls with the right one, for a velocity of any sign.
    """
    at = d * jnp.asarray([1.0, -1.0])
    lower = gridax.rusanov_flux(q, a * jnp.ones(1))
    return (lower - gridax.rusanov_flux(q + at, a * jnp.ones(1)))[0]


@claim({"psi": (3, 3), "q": (3, 3), "lx": (), "ly": ()}, positive=LENGTHS)
def centred_advection_variance(psi, q, lx, ly):
    """∑ q ∇·(q u) = 0 for non-divergent flow and the mean of two cells."""
    grid = box(wrapped(psi), lx, ly)
    u, v = gridax.grad_perp(wrapped(psi), grid)
    q = wrapped(q)
    out = gridax.advect(q, u, v, grid, scheme=Centred(2), bc=gridax.BC.periodic())
    return jnp.sum(q * out)


@claim({"q": ()}, false=True)
def upwind_advection_variance(q):
    """False: upwinding dissipates the variance, here of one cell in uniform flow."""
    q, u = wrapped(jnp.zeros((3, 3)).at[1, 1].set(q)), jnp.ones((5, 5))
    grid, walls = box(q, 3.0, 3.0), gridax.BC.periodic()
    out = gridax.advect(q, u, 0.0 * u, grid, scheme=Upwind(1), bc=walls)
    return jnp.sum(q * out)


@claim({"f": (5, 5), "k": (5, 5), "lx": (), "ly": ()}, positive=LENGTHS)
def diffusion_around_an_island(f, k, lx, ly):
    """∑ ∇·(κ∇f) = 0 over the wet cells, for any field κ."""
    return jnp.sum(gridax.diffuse(f, box(f, lx, ly), kappa=k, mask=BASIN))


@claim({"f": (5, 5), "lx": (), "ly": ()}, positive=LENGTHS)
def biharmonic_total(f, lx, ly):
    """∑ -∇²(∇²f) = 0 over the wet cells."""
    with without_barrier():
        out = gridax.biharmonic(f, box(f, lx, ly), kappa4=1.0, mask=BASIN)
    return jnp.sum(out)


@claim({"f": (5, 5), "k": (), "lx": (), "ly": ()}, positive=LENGTHS)
def biharmonic_variance(f, k, lx, ly):
    """∑ f (-κ₄∇⁴f) = -κ₄ ∑ (∇²f)²: it never raises the variance."""
    grid = box(f, lx, ly)
    lap = gridax.diffuse(f, grid, kappa=1.0, mask=BASIN)
    with without_barrier():
        out = gridax.biharmonic(f, grid, kappa4=k, mask=BASIN)
    return jnp.sum(f * out + k * lap**2)


@claim({"k": ()}, false=True)
def biharmonic_total_with_a_field(k):
    """False: κ₄ stands outside the divergence, so a field κ₄ keeps no total.

    Both fields are zero but in one corner of the basin.
    """
    f, k = (jnp.zeros((5, 5)).at[1, 1].set(x) for x in (1.0, k))
    with without_barrier():
        out = gridax.biharmonic(f, box(f, 3.0, 3.0), kappa4=k, mask=BASIN)
    return jnp.sum(out)


def column(x):
    """A column of cells ``[Nz]`` as a field ``[Nz, 3, 3]`` of one cell a level."""
    return jnp.broadcast_to(x[:, None, None], (x.shape[0], 3, 3))


def tower(nz, lz):
    """The uniform grid of a column of ``nz`` levels, ghost levels included."""
    return gridax.CartesianCGrid3D(Nx=3, Ny=3, Nz=nz, Lx=1.0, Ly=1.0, Lz=lz)


@claim({"q": (6,), "w": (6,), "lz": ()}, positive=("lz",))
def vertical_advection_total(q, w, lz):
    """∑ -∂(w q)/∂z = 0: a closed column ignores w on the floor and the lid."""
    grid = tower(6, lz)
    out = gridax.advect_vertical(column(q), column(w), grid, scheme=WENO(3))
    return jnp.sum(out)


def levels(z):
    """The grid of a column with levels at any heights ``z``."""
    one = jnp.arange(3.0)
    steps = {"_x": one, "_dx": None, "_y": one, "_dy": None, "_z": z, "_dz": None}
    return gridax.StretchedCGrid3D(Nx=3, Ny=3, Nz=z.shape[0], **steps, periodic=())


@claim({"f": (4,), "k": (4,), "z": (4,)})
def vertical_diffusion_total(f, k, z):
    """∑ ∂(κ ∂f/∂z)/∂z Δz = 0 in a closed column of uneven levels (by hand)."""
    grid = levels(z)
    out = gridax.diffuse_vertical(column(f), grid, kappa=column(k))
    return jnp.sum((out * grid.spacing("z"))[:, 1, 1])
