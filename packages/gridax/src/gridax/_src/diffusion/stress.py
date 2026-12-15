"""The divergence of a viscous stress, `stress_divergence`, and its biharmonic form.

An eddy viscosity for momentum (Smagorinsky, Leith, a learned one) is a field
``ν`` at T. The stress it makes is ``2νE``, with ``E`` the strain-rate tensor
with its trace removed: the tension ``D_T`` at T on the diagonal and the shear
``D_S`` at X off it. The tendency of the velocity is the divergence of that
stress, a difference of the stresses on the faces of each velocity cell, so it
moves momentum and makes none, and for ``ν ≥ 0`` it drains kinetic energy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import namespace_of

from gridax._src.advection.advect import Wall, check_wall
from gridax._src.api import grid_dispatch
from gridax._src.fields.located import located
from gridax._src.grid import CartesianCGrid2D
from gridax._src.operators._ghost import interior
from gridax._src.operators._utils import _spacing
from gridax._src.operators.stencils import _materialize


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray

__all__ = ["biharmonic_stress_divergence", "stress_divergence"]


@grid_dispatch
@located(("U", "V"), u="U", v="V", nu="T")
def stress_divergence(
    u: Float[Array, "*batch Ny Nx"],
    v: Float[Array, "*batch Ny Nx"],
    nu: float | Float[Array, "*batch Ny Nx"],
    grid: Any,
    *,
    mask: Any = None,
    wall: Wall = "closed",
) -> tuple[Float[Array, "*batch Ny Nx"], Float[Array, "*batch Ny Nx"]]:
    """The divergence of the viscous stress ``∇·(2νE)``, at U and V.

    With the tension ``D_T = δₓu − δ_y v`` at T, the shear ``D_S = δₓv + δ_y u``
    at X, and ``ν̄`` the mean of ``ν`` over the four cells around a corner:

        ∂ₜu[j, i+½] = δₓ(ν D_T) + δ_y(ν̄ D_S)
        ∂ₜv[j+½, i] = δₓ(ν̄ D_S) − δ_y(ν D_T)

    Each tendency is a difference of stresses on the faces of its cell, so in a
    periodic box ``∑ ∂ₜu = ∑ ∂ₜv = 0``, and with ``ν ≥ 0``

        ∑ (u ∂ₜu + v ∂ₜv) = −∑_T ν D_T² − ∑_X ν̄ D_S² ≤ 0.

    A constant ``ν`` gives ``ν∇²u`` and ``ν∇²v`` away from the walls, for any
    flow: the stress has no trace, so no gradient of the divergence appears.

    Args:
        u: The velocity u, at U.
        v: The velocity v, at V.
        nu: The viscosity ν ≥ 0: a number, or a field at T.
        grid: A 2-D Cartesian C-grid.
        mask: The wet cells, or None. Dry velocities and viscosities are read as
            zero, the shear stress is zero on a corner without four wet cells (the
            coast is free slip, and ``ν̄`` is a mean of wet cells only), and the
            tendency is zero on dry faces.
        wall: ``"closed"`` (the default): the four edges are free-slip walls with
            no normal flow. The velocity on the wall faces is read as zero, the
            shear stress on the wall corners is zero, the tendency on the wall
            faces is zero, and no ghost cell is read. ``"open"``: the stresses on
            the edges come from the ghost ring of ``u``, ``v`` and a field ``nu``
            (the outer U column and V row too), which the caller has filled, e.g.
            periodic; the tendency is written on every interior face. Not with a
            mask.

    Returns:
        The tendencies ``(∂ₜu, ∂ₜv)`` at U and V, with a zero ghost ring.

    Raises:
        NotImplementedError: If the grid is not a 2-D Cartesian C-grid, or
            ``wall="open"`` is given with a mask.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> x = np.broadcast_to(grid.coords("x", at="U"), grid.shape)
        >>> du, dv = gridax.stress_divergence(x**2, 0.0 * x, 0.5, grid, wall="open")
        >>> du[2].tolist()  # ν ∂²(x²)/∂x² = 1
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        >>> du, dv = gridax.stress_divergence(x**2, 0.0 * x, 0.5, grid)
        >>> [float(du[2, 0]), float(du[2, 4])]  # closed: zero on the wall faces
        [0.0, 0.0]
    """
    check_wall(wall, mask)
    return stress_divergence._impl(grid, u, v, nu, mask=mask, wall=wall)


@grid_dispatch
@located(("U", "V"), u="U", v="V", nu4="T")
def biharmonic_stress_divergence(
    u: Float[Array, "*batch Ny Nx"],
    v: Float[Array, "*batch Ny Nx"],
    nu4: float | Float[Array, "*batch Ny Nx"],
    grid: Any,
    *,
    mask: Any = None,
) -> tuple[Float[Array, "*batch Ny Nx"], Float[Array, "*batch Ny Nx"]]:
    """The biharmonic viscous stress ``−S(ν₄; S(1; u, v))``, at U and V.

    ``S(ν; u, v)`` is :func:`stress_divergence` on closed walls: the stress of
    the viscosity ``ν₄`` applied to the Laplacian of the velocity. A constant
    ``ν₄`` gives ``−ν₄∇⁴u`` and ``−ν₄∇⁴v`` away from the walls. The walls and the
    coast are free slip with no normal flow for the velocity and for its
    Laplacian, and no ghost cell is read. There is no ``wall="open"``: in a
    periodic box the box edges would act as walls, so a periodic model uses
    :func:`stress_divergence` with ``wall="open"`` instead.

    Args:
        u: The velocity u, at U.
        v: The velocity v, at V.
        nu4: The biharmonic viscosity ν₄ ≥ 0: a number, or a field at T.
        grid: A 2-D Cartesian C-grid.
        mask: The wet cells, or None, as in :func:`stress_divergence`.

    Returns:
        The tendencies ``(∂ₜu, ∂ₜv)`` at U and V, with a zero ghost ring.

    Raises:
        NotImplementedError: If the grid is not a 2-D Cartesian C-grid.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> u = np.ones(grid.shape)
        >>> du, dv = gridax.biharmonic_stress_divergence(u, 0.0 * u, 1.0, grid)
        >>> du.shape, float(abs(dv).max())
        ((6, 6), 0.0)
    """
    return biharmonic_stress_divergence._impl(grid, u, v, nu4, mask=mask)


# ----------------------------------------------------------------------
# Kernels on [*batch, Ny, Nx]
# ----------------------------------------------------------------------


def _wet(shape: tuple[int, int], mask: Any, wall: str) -> tuple[Any, Any, Any, Any]:
    """The points the kernel reads or writes at U, V, T and X, or four None.

    On closed walls they are the faces strictly inside the walls
    (``U[1:-1, 1:-2]``, ``V[1:-2, 1:-1]``), the interior cells and the corners
    strictly inside the walls (``X[1:-2, 1:-2]``), each and-ed with the wet
    points of ``mask`` (``kind="strict"`` at X). With ``wall="open"`` (and so no
    mask) every point is read. The mask may be traced, so it stays on the left.
    """
    if wall == "open":
        return None, None, None, None
    at_u, at_v, at_t, at_x = (np.zeros(shape, dtype=bool) for _ in range(4))
    at_u[1:-1, 1:-2] = True
    at_v[1:-2, 1:-1] = True
    at_t[1:-1, 1:-1] = True
    at_x[1:-2, 1:-2] = True
    if mask is None:
        return at_u, at_v, at_t, at_x
    return (
        mask.wet(at="U") & at_u,
        mask.wet(at="V") & at_v,
        mask.wet() & at_t,
        mask.wet(at="X", kind="strict") & at_x,
    )


def _stress_tendency(grid: Any, u: Any, v: Any, nu: Any, mask: Any, wall: str) -> Any:
    """The divergence of the stress of ``nu`` on ``(u, v)``, at U and V.

    The stresses are computed on one row and column beyond those that
    :func:`tensor_strain` and :func:`shear_strain` write, the T points
    ``[1:, 1:]`` and the X points ``[:-1, :-1]``, because the tendency on the
    edge faces reads them; on closed walls those beyond the walls are zero.
    The operands are broadcast to one leading shape first, so ``(y, x)`` and
    ``(level, y, x)`` operands give ``(level, y, x)`` tendencies.
    """
    xp = namespace_of(u, v, nu)
    nu = xp.asarray(nu)
    shape = xp.broadcast_shapes(u.shape, v.shape, nu.shape)
    u, v = xp.broadcast_to(u, shape), xp.broadcast_to(v, shape)
    if nu.ndim:
        nu = xp.broadcast_to(nu, shape)
    at_u, at_v, at_t, at_x = _wet(u.shape[-2:], mask, wall)
    if at_u is not None:
        # no flow through a wall or a dry face, and nothing read from land
        u, v = xp.where(at_u, u, 0.0), xp.where(at_v, v, 0.0)
        if nu.ndim:
            nu = xp.where(at_t, nu, 0.0)
    dx, dy = _spacing(grid, "x", u), _spacing(grid, "y", u)
    # D_T[j, i] = (u[j, i+½] - u[j, i-½]) / Δx - (v[j+½, i] - v[j-½, i]) / Δy,
    # for j, i = 1 .. N-1: [*batch, Ny-1, Nx-1]
    tension = (u[..., 1:, 1:] - u[..., 1:, :-1]) / dx - (
        v[..., 1:, 1:] - v[..., :-1, 1:]
    ) / dy
    # D_S[j+½, i+½] = (v[j+½, i+1] - v[j+½, i]) / Δx + (u[j+1, i+½] - u[j, i+½]) / Δy,
    # for j, i = 0 .. N-2: [*batch, Ny-1, Nx-1]
    shear = (v[..., :-1, 1:] - v[..., :-1, :-1]) / dx + (
        u[..., 1:, :-1] - u[..., :-1, :-1]
    ) / dy
    if nu.ndim:
        nu_t = nu[..., 1:, 1:]
        # nu_bar[j+½, i+½] = (nu[j, i] + nu[j, i+1] + nu[j+1, i] + nu[j+1, i+1]) / 4
        nu_x = 0.25 * (
            nu[..., :-1, :-1] + nu[..., :-1, 1:] + nu[..., 1:, :-1] + nu[..., 1:, 1:]
        )
    else:
        nu_t = nu_x = nu
    # the normal stress N = nu D_T at T, and the shear stress S = nu_bar D_S at X
    normal, off = nu_t * tension, nu_x * shear
    if at_t is not None:
        normal = xp.where(at_t[1:, 1:], normal, 0.0)
        off = xp.where(at_x[:-1, :-1], off, 0.0)
    # ∂ₜu[j, i+½] = (N[j, i+1] - N[j, i]) / Δx + (S[j+½, i+½] - S[j-½, i+½]) / Δy
    du = (normal[..., :-1, 1:] - normal[..., :-1, :-1]) / dx + (
        off[..., 1:, 1:] - off[..., :-1, 1:]
    ) / dy
    # ∂ₜv[j+½, i] = (S[j+½, i+½] - S[j+½, i-½]) / Δx - (N[j+1, i] - N[j, i]) / Δy
    dv = (off[..., 1:, 1:] - off[..., 1:, :-1]) / dx - (
        normal[..., 1:, :-1] - normal[..., :-1, :-1]
    ) / dy
    du = interior(du.astype(u.dtype), u)
    dv = interior(dv.astype(v.dtype), v)
    if at_u is not None:
        du, dv = xp.where(at_u, du, 0.0), xp.where(at_v, dv, 0.0)
    return du, dv


@stress_divergence.register(CartesianCGrid2D)
def _stress_divergence(
    grid: Any, u: Any, v: Any, nu: Any, *, mask: Any, wall: str
) -> tuple[Any, Any]:
    """The divergence of the viscous stress on a 2-D Cartesian C-grid."""
    return _stress_tendency(grid, u, v, nu, mask, wall)


@biharmonic_stress_divergence.register(CartesianCGrid2D)
def _biharmonic_stress_divergence(
    grid: Any, u: Any, v: Any, nu4: Any, *, mask: Any
) -> tuple[Any, Any]:
    """The biharmonic viscous stress on a 2-D Cartesian C-grid, on closed walls."""
    # the second pass reads the first at several offsets: keep it as one buffer
    lap_u, lap_v = (
        _materialize(f) for f in _stress_tendency(grid, u, v, 1.0, mask, "closed")
    )
    du, dv = _stress_tendency(grid, lap_u, lap_v, nu4, mask, "closed")
    return -du, -dv
