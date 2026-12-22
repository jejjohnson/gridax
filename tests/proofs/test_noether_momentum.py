"""The vortex force of Arakawa and Lamb (1981) does no work, on 3 x 3 periodic cells."""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp

from tests.proofs._cells import claim


SHAPES = {"q": (3, 3), "u": (3, 3), "v": (3, 3), "lx": (), "ly": ()}
LENGTHS = ("lx", "ly")


def work(q, u, v, lx, ly, form):
    """∑ (u du + v dv) of the vortex force, over the cells of a periodic box."""
    grid = gridax.CartesianCGrid2D(Nx=7, Ny=7, Lx=lx, Ly=ly)
    halo = [jnp.pad(field, 2, mode="wrap") for field in (q, u, v)]
    du, dv = gridax.vortex_force(*halo, grid, form=form)
    return jnp.sum(u * du[2:-2, 2:-2]) + jnp.sum(v * dv[2:-2, 2:-2])


@claim(SHAPES, positive=LENGTHS)
def arakawa_lamb_work(q, u, v, lx, ly):
    """∑ (u du + v dv) = 0"""
    return work(q, u, v, lx, ly, "arakawa_lamb")


@claim(SHAPES, positive=LENGTHS, false=True)
def enstrophy_form_work(q, u, v, lx, ly):
    """False: this form keeps the enstrophy, not the energy."""
    return work(q, u, v, lx, ly, "enstrophy")
