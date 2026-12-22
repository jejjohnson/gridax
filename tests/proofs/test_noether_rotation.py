"""What the vortex force and the advection of momentum conserve, on 3 x 3 cells.

The box is periodic, except for the Coriolis force in a basin. The vorticity
``q`` at the corners is free, so a budget holds for ``q = (ζ + f)/h`` too. Where
``lx`` is not free the cells are 1 wide, which only picks the unit of length, and
where ``ly`` is not free either they are 1 x 2.
"""

from __future__ import annotations

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
import numpy as np

from tests.proofs._cells import box, claim, wrapped


LENGTHS = ("lx", "ly")
FLOW = {"q": (3, 3), "u": (3, 3), "v": (3, 3), "lx": (), "ly": ()}
STREAM = {"psi": (3, 3), "ly": ()}

# A basin of eight wet cells around an island.
WET = np.zeros((5, 5), dtype=bool)
WET[1:-1, 1:-1] = True
WET[2, 2] = False
BASIN = gridax.Mask2D.from_mask(WET)


def cells(f, width=1):
    """The cells of the box, without the ghost layers."""
    return f[width:-width, width:-width]


def force(q, u, v, lx, ly, form):
    """The vortex force on the cells of the periodic box."""
    q, u, v = wrapped(q), wrapped(u), wrapped(v)
    du, dv = gridax.vortex_force(q, u, v, box(q, lx, ly), form=form)
    return cells(du), cells(dv)


def rotation(u, v, lx, ly):
    """The curl of a vector on the periodic box."""
    u, v = wrapped(u), wrapped(v)
    return cells(gridax.curl(u, v, box(u, lx, ly)))


def potential_enstrophy_change(q, u, v, lx, ly, form):
    """d/dt ∑ ½ h q² for ∂ₜh = -∇·(u, v), with h the mean of four cells.

    ``h q = ζ + f`` gives ``∂ₜ(½ h q²) = q ∂ₜζ - ½ q² ∂ₜh``.
    """
    dzeta = rotation(*force(q, u, v, lx, ly, form), lx, ly)
    u, v = wrapped(u), wrapped(v)
    grid = box(u, lx, ly)
    dh = wrapped(-cells(gridax.divergence(u, v, grid)))
    dh = cells(gridax.interpolate(dh, grid, src="T", dst="X"))
    return jnp.sum(q * dzeta - 0.5 * q**2 * dh)


@claim(FLOW, positive=LENGTHS)
def energy_form_work(q, u, v, lx, ly):
    """∑ (u du + v dv) = 0 for the products at the corners."""
    du, dv = force(q, u, v, lx, ly, "energy")
    return jnp.sum(u * du + v * dv)


@claim(FLOW, positive=LENGTHS)
def enstrophy_form_potential_enstrophy(q, u, v, lx, ly):
    """d/dt ∑ ½ h q² = 0 for the products on the faces, with divergence."""
    return potential_enstrophy_change(q, u, v, lx, ly, "enstrophy")


@claim({"q": (3, 3), "u": (3, 3), "v": (3, 3)})
def arakawa_lamb_potential_enstrophy(q, u, v):
    """d/dt ∑ ½ h q² = 0 for the scheme of Arakawa and Lamb, with divergence."""
    return potential_enstrophy_change(q, u, v, 3.0, 6.0, "arakawa_lamb")


@claim({"q": ()}, false=True)
def energy_form_potential_enstrophy(q):
    """False: this form keeps the energy, not the potential enstrophy.

    Two values of ``q`` and one of ``u`` and ``v`` are not zero.
    """
    zero = jnp.zeros((3, 3))
    q, u = zero.at[1, 1].set(q).at[1, 0].set(1.0), zero.at[1, 1].set(1.0)
    return potential_enstrophy_change(q, u, u, 3.0, 3.0, "energy")


@claim({"h": (3, 3), "u": (3, 3), "v": (3, 3)})
def shallow_water_energy(h, u, v):
    """d/dt ∑ (h K + ½ h²) = 0 for ∂ₜh = -∇·(h̄u, h̄v) and ∂ₜu = -∇(K + h).

    With the thickness averaged to the faces, with g = 1. The vortex force
    of ``(h̄u, h̄v)`` adds no energy by `energy_form_work`.
    """
    grid = box(wrapped(h), 3.0, 6.0)

    def on_faces(at):
        return cells(gridax.interpolate(wrapped(h), grid, src="T", dst=at))

    def kinetic(u, v):
        return cells(gridax.kinetic_energy(wrapped(u), wrapped(v), grid))

    fu, fv = on_faces("U") * u, on_faces("V") * v
    dh = -cells(gridax.divergence(wrapped(fu), wrapped(fv), grid))
    p = kinetic(u, v) + h
    du, dv = (-cells(x) for x in gridax.gradient(wrapped(p), grid))
    # K is quadratic: its derivative along (du, dv) is what the square leaves
    dk = kinetic(u + du, v + dv) - kinetic(u, v) - kinetic(du, dv)
    return jnp.sum(p * dh + h * dk)


def advected(psi, lx, ly, form):
    """The flow of a streamfunction on the periodic box, and its advection."""
    psi = wrapped(psi)
    u, v = (cells(x) for x in gridax.grad_perp(psi, box(psi, lx, ly)))
    wide_u, wide_v = wrapped(u, 2), wrapped(v, 2)
    du, dv = gridax.advect_momentum(wide_u, wide_v, box(wide_u, lx, ly), form=form)
    return u, v, cells(du, 2), cells(dv, 2)


@claim(STREAM, positive=("ly",))
def advect_momentum_energy(psi, ly):
    """∑ (u du + v dv) = 0 for non-divergent flow, by the default form."""
    u, v, du, dv = advected(psi, 3.0, ly, "energy")
    return jnp.sum(u * du + v * dv)


@claim({"psi": (3, 3)})
def advect_momentum_enstrophy(psi):
    """∑ ζ dζ = 0 for non-divergent flow, by the enstrophy form."""
    u, v, du, dv = advected(psi, 3.0, 6.0, "enstrophy")
    return jnp.sum(rotation(u, v, 3.0, 6.0) * rotation(du, dv, 3.0, 6.0))


@claim({"u": ()}, false=True)
def advect_momentum_energy_divergent(u):
    """False: the energy of a flow with divergence needs its thickness.

    Two values of ``u`` are not zero.
    """
    u = jnp.zeros((3, 3)).at[1, 1].set(u).at[1, 2].set(1.0)
    a = wrapped(u, 2)
    du, _ = gridax.advect_momentum(a, 0.0 * a, box(a, 3.0, 3.0))
    return jnp.sum(u * cells(du, 2))


@claim({"f": (5, 5), "u": (3, 3), "v": (3, 3), "lx": (), "ly": ()}, positive=LENGTHS)
def coriolis_work(f, u, v, lx, ly):
    """∑ (u du + v dv) = 0 around an island, for any field f."""
    u, v = jnp.pad(u, 1), jnp.pad(v, 1)
    du, dv = gridax.coriolis(u, v, box(f, lx, ly), f=f, mask=BASIN)
    return jnp.sum(u * du + v * dv)
