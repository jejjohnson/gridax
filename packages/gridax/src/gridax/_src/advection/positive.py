"""The positive flux limiter, `limit_outflow`.

A cell cannot give away more than it holds. The fluxes out of a cell that would
empty it within the step are scaled down by one factor, so any flux (advective
with any scheme, or diffusive) keeps a non-negative field non-negative at any
step. Every face has one donor, so it takes one factor and stays shared by its
two cells: the limited fluxes are as conservative as the given ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import namespace_of, set_at

from gridax._src.api import grid_dispatch
from gridax._src.boundary.atoms import Periodic
from gridax._src.boundary.fill import BC, fill_ghosts, wrapped_mask, wrapping
from gridax._src.boundary.regions import embed
from gridax._src.fields.located import located
from gridax._src.grid import CartesianCGrid2D, SphericalCGrid2D
from gridax._src.operators._utils import (
    _metric_like,
    _safe_div_cos,
    _spacing,
    without_dry,
)


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray

__all__ = ["limit_outflow"]


@grid_dispatch
@located(("U", "V"), flux_x="U", flux_y="V", q="T")
def limit_outflow(
    flux_x: Float[Array, "*batch Ny Nx"],
    flux_y: Float[Array, "*batch Ny Nx"],
    q: Float[Array, "*batch Ny Nx"],
    grid: Any,
    *,
    dt: float | Float[Array, ""],
    mask: Any = None,
    bc: BC | None = None,
) -> tuple[Float[Array, "*batch Ny Nx"], Float[Array, "*batch Ny Nx"]]:
    """Scale the fluxes so that a step keeps ``q`` non-negative.

    ``F ← r F``, with ``r = min(1, q / (Δt Σ outflow))`` of the cell the flux
    leaves, so that ``q − Δt ∇·F ≥ 0`` to rounding wherever ``q ≥ 0``
    (Skamarock 2006, eqs. 7 and 8). ``Σ outflow`` is the divergence of the
    outgoing fluxes of the cell alone. The inflow is not counted, so the bound
    holds whatever the neighbours lose. The sum of ``q`` changes as with the
    given fluxes: each face is scaled once, for both of its cells.

    The bound is on one forward-Euler step of ``dt``. A strong-stability-
    preserving Runge-Kutta scheme is made of such steps, so limit every stage,
    with the same ``dt``.

    Args:
        flux_x: The flux Fˣ through the faces at U, positive along x, e.g. from
            :func:`gridax.reconstruct`.
        flux_y: The flux Fʸ through the faces at V, positive along y.
        q: The transported amount q, cell averages at T. A cell where it is
            negative gives nothing away.
        grid: A 2-D C-grid, Cartesian or spherical.
        dt: The time step Δt.
        mask: The wet cells, a 2-D mask, or None. No flux crosses a dry face, and
            dry values are not read.
        bc: The condition of ``q`` on the faces, a ``gridax.BC``, or None. Along an
            axis with ``Periodic`` faces the ring of the fluxes is wrapped, so the
            result can go to :func:`gridax.divergence` as it is. Elsewhere the flux
            through an edge face is the caller's: it is limited where it leaves the
            domain, and kept where it enters.

    Returns:
        The limited fluxes, at U and V. Where no cell would go negative they are
        the given ones, bit for bit.

    Raises:
        NotImplementedError: If the grid is not a 2-D C-grid.

    Examples:
        One cell holds 1, and a step would take 2 out of it:

        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(3, 3, 3.0, 3.0)
        >>> q = np.zeros(grid.shape)
        >>> q[2, 2] = 1.0
        >>> flux_x, flux_y = 2.0 * q, 0.0 * q
        >>> flux_x, flux_y = gridax.limit_outflow(flux_x, flux_y, q, grid, dt=1.0)
        >>> (q - gridax.divergence(flux_x, flux_y, grid))[2].tolist()
        [0.0, 0.0, 0.0, 1.0, 0.0]
    """
    periodic = [
        axis
        for axis in grid.axes
        if bc is not None and isinstance(bc.faces.get(axis, (None,))[0], Periodic)
    ]
    mask = wrapped_mask(mask, grid, periodic, bc, periodic=False)
    return limit_outflow._impl(
        grid, flux_x, flux_y, q, dt=dt, mask=mask, periodic=periodic
    )


@limit_outflow.register(CartesianCGrid2D)
@limit_outflow.register(SphericalCGrid2D)
def _limit_outflow_staggered(
    grid: Any,
    flux_x: Any,
    flux_y: Any,
    q: Any,
    *,
    dt: Any,
    mask: Any,
    periodic: list[str],
) -> tuple[Any, Any]:
    """The limited fluxes on a Cartesian or spherical C-grid.

    r[j, i]      = min(1, q[j, i] / (Δt outflow[j, i]))
    Fˣ[j, i+½] ← Fˣ[j, i+½] × (r[j, i] if Fˣ[j, i+½] > 0 else r[j, i+1])
    Fʸ[j+½, i] ← Fʸ[j+½, i] × (r[j, i] if Fʸ[j+½, i] > 0 else r[j+1, i])
    """
    xp = namespace_of(flux_x, flux_y, q, dt)
    flux_x = without_dry(flux_x, mask, "U", 2)
    flux_y = without_dry(flux_y, mask, "V", 2)
    q = without_dry(q, mask, "T", 2)

    def wrapped(f: Any, point: str) -> Any:
        """``f`` with its ghost ring filled along the periodic axes."""
        if not periodic:
            return f
        return fill_ghosts(f, grid, wrapping(periodic), stagger=point)

    flux_x, flux_y = wrapped(flux_x, "U"), wrapped(flux_y, "V")
    outflow = _outflow(grid, flux_x, flux_y)
    # what the step takes, in the dtype of the fluxes
    taken = xp.asarray(dt, dtype=outflow.dtype) * outflow
    held = q[..., 1:-1, 1:-1]
    held = xp.where(held > 0.0, held, 0.0)
    # r = held / taken where more is taken than held. The safe denominator keeps
    # the gradient finite in a cell that gives nothing. So does the floor √tiny
    # (1e-19 in float32) in one that gives less than that: taken⁻² would overflow
    floor = float(xp.finfo(outflow.dtype).smallest_normal) ** 0.5
    over = (taken > held) & (taken > floor)
    inner = xp.where(over, held / xp.where(over, taken, 1.0), 1.0)
    # a ghost cell that is not wrapped is outside the domain, and is not limited
    factor = wrapped(embed(inner, grid, fill=1.0), "T")

    # the last index has no face of the grid, and keeps its value
    east, north = (
        (..., slice(None), slice(None, -1)),
        (..., slice(None, -1), slice(None)),
    )
    x_donor = xp.where(flux_x[east] > 0.0, factor[..., :, :-1], factor[..., :, 1:])
    y_donor = xp.where(flux_y[north] > 0.0, factor[..., :-1, :], factor[..., 1:, :])
    limited_x = set_at(flux_x, east, (flux_x[east] * x_donor).astype(flux_x.dtype))
    limited_y = set_at(flux_y, north, (flux_y[north] * y_donor).astype(flux_y.dtype))
    return wrapped(limited_x, "U"), wrapped(limited_y, "V")


def _outflow(grid: Any, flux_x: Any, flux_y: Any) -> Any:
    """The divergence of the outgoing fluxes of each interior cell, ``≥ 0``.

        ([Fˣ[i+½]]₊ + [−Fˣ[i−½]]₊) / Δx + ([Fʸ[j+½]]₊ + [−Fʸ[j−½]]₊) / Δy

    On a sphere, with the metric of the divergence:

        1 / (R cos φ_T) [ ([Fˣ_E]₊ + [−Fˣ_W]₊) / Δλ
        + (cos φ_N [Fʸ_N]₊ + cos φ_S [−Fʸ_S]₊) / Δφ ]
    """
    xp = namespace_of(flux_x, flux_y)

    def out(f: Any) -> Any:
        """The part of ``f`` that is positive."""
        return xp.where(f > 0.0, f, 0.0)

    along_x = out(flux_x[..., 1:-1, 1:-1]) + out(-flux_x[..., 1:-1, :-2])
    to_north, to_south = out(flux_y[..., 1:-1, 1:-1]), out(-flux_y[..., :-2, 1:-1])
    if not isinstance(grid, SphericalCGrid2D):
        return along_x / _spacing(grid, "x", flux_x) + (to_north + to_south) / _spacing(
            grid, "y", flux_y
        )
    cos_v = _metric_like(grid._cos_lat("V"), flux_y)
    cos_t = _metric_like(grid._cos_lat("T"), flux_x)[1:-1, 1:-1]
    dlon, dlat = _metric_like(grid.dlon, flux_x), _metric_like(grid.dlat, flux_y)
    along_y = cos_v[1:-1, 1:-1] * to_north + cos_v[:-2, 1:-1] * to_south
    return _safe_div_cos(
        along_x / dlon + along_y / dlat, cos_t, _metric_like(grid.R, flux_x)
    )
