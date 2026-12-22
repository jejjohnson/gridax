"""Symmetry of the operators behind the elliptic solvers.

Conjugate gradients and the V-cycle need it. On 3 x 3 cells with a dry one in the
middle, and between 5 x 5 and 3 x 3 points for the transfers of multigrid.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp
import numpy as np
from gridax._src.solvers.multigrid import _prolongate, _restrict
from gridax.solvers import masked_laplacian, masked_neumann_laplacian

from tests.proofs._cells import claim


WET = np.ones((3, 3))
WET[1, 1] = 0.0
PAIR = {"f": (3, 3), "g": (3, 3), "dx": (), "dy": (), "lam": ()}


def asymmetry(operator, f, g, dx, dy, lam):
    """∑ (g A f - f A g) for A = ∇² - λ around an island."""
    mask = jnp.asarray(WET)
    return jnp.sum(
        g * operator(f, mask, dx, dy, lam) - f * operator(g, mask, dx, dy, lam)
    )


@claim(PAIR, positive=("dx", "dy"))
def dirichlet_laplacian_symmetry(f, g, dx, dy, lam):
    """∑ g A f = ∑ f A g with zero on the coast."""
    return asymmetry(masked_laplacian, f, g, dx, dy, lam)


@claim(PAIR, positive=("dx", "dy"))
def neumann_laplacian_symmetry(f, g, dx, dy, lam):
    """∑ g A f = ∑ f A g with no flux through the coast."""
    return asymmetry(masked_neumann_laplacian, f, g, dx, dy, lam)


@claim({"f": (3, 3), "dx": (), "dy": ()}, positive=("dx", "dy"))
def neumann_laplacian_total(f, dx, dy):
    """∑ ∇²f = 0 with no flux through the coast: the solvability condition."""
    return jnp.sum(masked_neumann_laplacian(f, jnp.asarray(WET), dx, dy))


@claim({"f": (3, 3)}, false=True)
def dirichlet_laplacian_total(f):
    """False: a flux crosses a coast that holds the field at zero."""
    return jnp.sum(masked_laplacian(f, jnp.asarray(WET), 1.0, 1.0))


@claim({"fine": (5, 5), "coarse": (3, 3), "scale": (5, 5), "wet": (3, 3)})
def multigrid_transfers_adjoint(fine, coarse, scale, wet):
    """∑ c (R f) = ¼ ∑ f (P c) for any masks: R = Pᵀ/4."""
    down = _restrict(fine, scale, wet)
    return jnp.sum(coarse * down) - 0.25 * jnp.sum(
        fine * _prolongate(coarse, wet, scale)
    )
