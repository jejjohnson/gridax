"""Harmonic diffusion between closed walls, on 3 x 3 and 2 x 2 interior cells."""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp

from tests.proofs._cells import claim


LENGTHS = ("lx", "ly")


def diffusion(f, kappa, lx, ly, wall="closed"):
    """∇·(κ∇f) on the full grid, [Ny, Nx]."""
    ny, nx = f.shape
    grid = gridax.CartesianCGrid2D(Nx=nx, Ny=ny, Lx=lx, Ly=ly)
    return gridax.diffuse(f, grid, kappa=kappa, wall=wall)


@claim({"f": (5, 5), "k": (5, 5), "lx": (), "ly": ()}, positive=LENGTHS)
def diffusion_total(f, k, lx, ly):
    """∑ ∇·(κ∇f) = 0, for any field κ."""
    return jnp.sum(diffusion(f, k, lx, ly))


@claim({"f": (4, 4), "k": (), "lx": (), "ly": ()}, positive=(*LENGTHS, "k"), false=True)
def diffusion_total_open(f, k, lx, ly):
    """False: an open wall lets the tracer out."""
    return jnp.sum(diffusion(f, k, lx, ly, wall="open"))


# Finished by hand in lean/Noether/Proofs/DiffusionVariance.lean.
@claim(
    {"f": (2, 2), "k": (), "lx": (), "ly": ()},
    positive=(*LENGTHS, "k"),
    never_positive=True,
)
def diffusion_variance(f, k, lx, ly):
    """∑ f ∇·(κ∇f) ≤ 0: diffusion never raises the variance."""
    f = jnp.pad(f, 1)
    return jnp.sum(f * diffusion(f, k, lx, ly))
