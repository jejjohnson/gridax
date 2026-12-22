"""What the moves between points, the ghost ring and the face values are exact for.

In 1-D on 3 to 6 cells, and on 3 x 3 cells for the corners. A sum weighted by free
numbers ``w`` is zero only if every term is, so it claims each of them.
"""

from __future__ import annotations

import warnings

import pytest


pytest.importorskip("noether")

import gridax
import jax.numpy as jnp
import numpy as np
from gridax.schemes import WENO, Centred

from tests.proofs._cells import box, claim, wrapped


LINE = gridax.BC.periodic("x")


def line(nx, lx=1.0):
    """The uniform 1-D grid of ``nx`` points, ghost cells included."""
    return gridax.CartesianCGrid1D(Nx=nx, Lx=lx)


# ----------------------------------------------------------------------
# Moves
# ----------------------------------------------------------------------


@claim({"w": (4,), "a": (4,), "lx": ()}, positive=("lx",))
def interpolation_of_a_cubic(w, a, lx):
    """`Centred(4)` gives a cubic its value on every face, next to a wall too."""
    grid = line(6, lx)

    def cubic(at):
        x = grid.coords("x", at=at)
        return a[0] + a[1] * x + a[2] * x**2 + a[3] * x**3

    got = gridax.interpolate(cubic("T"), grid, src="T", dst="U", scheme=Centred(4))
    return jnp.sum(w * (got - cubic("U"))[1:-1])


@claim({"f": (3, 3), "g": (3, 3), "lx": (), "ly": ()}, positive=("lx", "ly"))
def interpolation_to_corners_adjoint(f, g, lx, ly):
    """∑_X g f‾ = ∑_T f g‾ on a periodic box: T to X is the adjoint of X to T."""
    f, g = wrapped(f), wrapped(g)
    grid = box(f, lx, ly)
    at_x = gridax.interpolate(f, grid, src="T", dst="X")
    return jnp.sum(g * at_x - f * gridax.interpolate(g, grid, src="X", dst="T"))


@claim({"f": (5,), "g": (5,), "lx": ()}, positive=("lx",))
def wide_difference_adjoint(f, g, lx):
    """∑_U g δₓf = -∑_T f δₓg on a periodic line, for four points."""
    grid, f, g = line(7, lx), jnp.pad(f, 1), jnp.pad(g, 1)

    def slope(x, src, dst):
        scheme = Centred(4)
        return gridax.difference(
            x, grid, axis="x", src=src, dst=dst, scheme=scheme, bc=LINE
        )

    return jnp.sum(g * slope(f, "T", "U") + f * slope(g, "U", "T"))


@claim({"f": (4,), "g": (4,)})
def stagger_collocate_adjoint(f, g):
    """∑_U g f‾ = ∑_T f g‾ on a periodic line, for the moves between two grids."""
    grid = gridax.CartesianAGrid1D.from_interior(4, 4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gridax.LossyConversionWarning)
        at_u = gridax.stagger(f, grid, dst="U", bc=LINE)[1:-1]
        at_t = gridax.collocate(jnp.pad(g, 1, mode="wrap"), grid.staggered(), src="U")
    return jnp.sum(g * at_u - f * at_t)


@claim({"u": (4,)})
def there_and_back(u):
    """U to T to U is the filter ¼ (1, 2, 1)."""
    grid = gridax.CartesianCGrid1D.from_interior(4, 4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gridax.LossyConversionWarning)
        at_t = gridax.collocate(jnp.pad(u, 1, mode="wrap"), grid, src="U")
        back = gridax.stagger(at_t, grid.collocated(), dst="U", bc=LINE)
    return back[2] - 0.25 * (u[0] + 2.0 * u[1] + u[2])


@claim({"f": (4,)}, false=True)
def there_and_back_is_lossless(f):
    """False: T to U to T does not give the field again."""
    grid = gridax.CartesianAGrid1D.from_interior(4, 4.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gridax.LossyConversionWarning)
        at_u = gridax.stagger(f, grid, dst="U", bc=LINE)
        back = gridax.collocate(at_u, grid.staggered(), src="U")
    return back[1] - f[1]


# ----------------------------------------------------------------------
# The ghost ring
# ----------------------------------------------------------------------


@claim({"f": (3,), "a": (), "b": (), "c": (), "lx": (), "w": (2,)}, positive=("lx",))
def robin_wall(f, a, b, c, lx, w):
    """a φ + b ∂φ/∂n = c on both walls, with φ and its slope from two cells
    (by hand).
    """
    grid = line(5, lx)
    walls = gridax.BC(x=gridax.Robin(a, b, c))
    f = gridax.fill_ghosts(jnp.pad(f, 1), grid, walls)
    dx = grid.spacing("x")

    def condition(ghost, cell):
        return a * 0.5 * (ghost + cell) + b * (ghost - cell) / dx - c

    return w[0] * condition(f[0], f[1]) + w[1] * condition(f[-1], f[-2])


@claim({"f": (5,), "value": (), "lx": ()}, positive=("lx",))
def coast_holds_the_wall_value(f, value, lx):
    """φ = value halfway between a wet and a dry cell, on both sides of an island."""
    grid = line(7, lx)
    mask = gridax.Mask1D.from_mask(np.array([1, 1, 1, 0, 1, 1, 1], dtype=bool))
    walls = gridax.BC(x=gridax.Dirichlet(value))
    out = gridax.fill_ghosts(jnp.pad(f, 1), grid, walls, mask=mask)
    return out[3] - (2.0 * value - 0.5 * (out[2] + out[4]))


@claim({"f": (4,), "a": (3,), "lx": (), "w": (2,)}, positive=("lx",))
def extrapolation_of_a_parabola(f, a, lx, w):
    """`Extrapolation(2)` continues a parabola past both walls."""
    grid = line(6, lx)
    x = grid.coords("x")
    f = a[0] + a[1] * x + a[2] * x**2
    walls = gridax.BC(x=gridax.Extrapolation(2))
    out = gridax.fill_ghosts(f.at[0].set(0.0).at[-1].set(0.0), grid, walls)
    return w[0] * (out - f)[0] + w[1] * (out - f)[-1]


# ----------------------------------------------------------------------
# Face values
# ----------------------------------------------------------------------


@claim({"c": (), "u": ()})
def uniform_field_on_a_face(c, u):
    """The flux of a uniform field c is c u: the weights of WENO3 sum to 1."""
    q, u = c * jnp.ones(4), u * jnp.ones(4)
    flux = gridax.reconstruct(q, u, line(4), axis="x", scheme=WENO(3))
    return flux[1] - c * u[1]


def face(q, scheme):
    """The face value downstream of the middle one of three cells."""
    return gridax.reconstruct(q, jnp.ones(4), line(4), axis="x", scheme=scheme)[1]


@claim({"q": (4,)}, never_positive=True)
def weno3_between_its_candidates(q):
    """The WENO3 face value lies between those of its two stencils (by hand).

    It need not lie between the two cells: (½, 0, 1) gives a value below 0.
    """
    value = face(q, WENO(3))
    upwind, centred = 1.5 * q[1] - 0.5 * q[0], 0.5 * (q[1] + q[2])
    return (value - upwind) * (value - centred)
