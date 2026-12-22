"""What stays exact on a sphere, on 1 x 1 to 3 x 3 cells and one set of latitudes.

The operators compare cos φ with zero to find a pole, so the cosines here are
numbers, multiples of 1/16 that a float holds exactly. The radius, the steps in
longitude and latitude and the fields are free.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
import numpy as np
from gridax.schemes import Upwind

from tests.proofs._cells import claim


METRIC = {"radius": (), "dlon": (), "dlat": ()}
POSITIVE = ("radius", "dlon", "dlat")

# cos φ of the T rows and of the V rows, from the south ghost ring.
COS_T = np.array([8, 11, 14, 13, 9]) / 16
COS_V = np.array([10, 13, 15, 12, 7]) / 16


def sphere(f, radius, dlon, dlat):
    """The grid of a field ``[Ny, Nx]`` on a sphere of any radius and steps."""
    ny, nx = f.shape

    def rows(cos):
        return jnp.broadcast_to(jnp.asarray(cos[:ny, None]), (ny, nx))

    return gridax.SphericalCGrid2D(
        Nx=nx,
        Ny=ny,
        Lx=radius * dlon * (nx - 2),
        Ly=radius * dlat * (ny - 2),
        dlon=dlon,
        dlat=dlat,
        R=radius,
        _lat=jnp.zeros(ny),
        _lon=jnp.zeros(nx),
        _cos_lat_T=rows(COS_T),
        _cos_lat_V=rows(COS_V),
    )


def total(f):
    """∑ f cos φ over the interior cells: the area of a cell goes as cos φ_T."""
    ny = f.shape[0]
    return jnp.sum((f * COS_T[:ny, None])[1:-1, 1:-1])


@claim({"f": (4, 4), **METRIC}, positive=POSITIVE)
def sphere_streamfunction_divergence(f, radius, dlon, dlat):
    """∇·(∇⊥ψ) = 0 at a cell."""
    grid = sphere(f, radius, dlon, dlat)
    return gridax.divergence(*gridax.grad_perp(f, grid), grid)[2, 2]


@claim({"f": (4, 4), **METRIC}, positive=POSITIVE)
def sphere_gradient_curl(f, radius, dlon, dlat):
    """∇×(∇f) = 0 at a corner."""
    grid = sphere(f, radius, dlon, dlat)
    return gridax.curl(*gridax.gradient(f, grid), grid)[1, 1]


@claim({"f": (4, 4), **METRIC}, positive=POSITIVE)
def sphere_laplacian_is_divergence_of_gradient(f, radius, dlon, dlat):
    """∇²f = ∇·(∇f) at a cell."""
    grid = sphere(f, radius, dlon, dlat)
    flux = gridax.gradient(f, grid)
    return (gridax.laplacian(f, grid) - gridax.divergence(*flux, grid))[2, 2]


@claim({"f": (5, 5), "k": (5, 5), **METRIC}, positive=POSITIVE)
def sphere_diffusion_total(f, k, radius, dlon, dlat):
    """∑ ∇·(κ∇f) cos φ = 0 between closed walls, for any field κ."""
    grid = sphere(f, radius, dlon, dlat)
    return total(gridax.diffuse(f, grid, kappa=k))


@claim({"q": (4, 4), "u": (4, 4), "v": (4, 4), **METRIC}, positive=POSITIVE)
def sphere_advection_total(q, u, v, radius, dlon, dlat):
    """∑ ∇·(q u) cos φ = 0, with no flow through the walls."""
    grid = sphere(q, radius, dlon, dlat)
    u, v = u.at[:, jnp.array([0, 2])].set(0.0), v.at[jnp.array([0, 2])].set(0.0)
    walls = gridax.BC.no_flux()
    return total(gridax.advect(q, u, v, grid, scheme=Upwind(1), bc=walls))


@claim({"h": (4, 4), "f0": (), "g": (), **METRIC}, positive=(*POSITIVE, "f0"))
def geostrophic_flow_divergence(h, f0, g, radius, dlon, dlat):
    """∇·u_g = 0 at a cell, for one f."""
    grid = sphere(h, radius, dlon, dlat)
    f = f0 * jnp.ones(h.shape)
    flow = gridax.geostrophic_velocity(h, grid, f=f, gravity=g)
    return gridax.divergence(*flow, grid)[2, 2]


@claim({"q": (3, 3), "u": (2, 3), "v": (3,), **METRIC}, positive=POSITIVE)
def sphere_vortex_force_work(q, u, v, radius, dlon, dlat):
    """∑ (u du cos φ_T + v dv cos φ_V) = 0 in a channel, for any q on its corners."""

    def ring(rows):
        return jnp.pad(rows, ((0, 0), (1, 1)), mode="wrap")

    # the walls are the first and the last row of q; no flow crosses them
    q = jnp.pad(ring(q), ((0, 1), (0, 0)))
    u = jnp.pad(ring(u), ((1, 1), (0, 0)))
    v = jnp.pad(ring(v[None]), ((1, 2), (0, 0)))
    grid = sphere(q, radius, dlon, dlat)
    du, dv = gridax.vortex_force(q, u, v, grid, form="arakawa_lamb")
    work = u * du * COS_T[:4, None] + v * dv * COS_V[:4, None]
    return jnp.sum(work[1:-1, 1:-1])


@claim({"h": (4, 4), "f": (4, 4), "g": (), **METRIC}, positive=POSITIVE, false=True)
def geostrophic_flow_divergence_beta(h, f, g, radius, dlon, dlat):
    """False: where f varies, the geostrophic flow diverges."""
    grid = sphere(h, radius, dlon, dlat)
    flow = gridax.geostrophic_velocity(h, grid, f=f, gravity=g)
    return gridax.divergence(*flow, grid)[2, 2]
