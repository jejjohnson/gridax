"""Cartesian Arakawa C-grid containers (1-D, 2-D, 3-D).

These are the standard uniform-spacing Cartesian grids used by the
core finite-volume operators in finitevolX.  They are concrete
subclasses of :class:`CurvilinearGrid1D` / ``2D`` / ``3D`` and add an
origin, the constructor :meth:`from_interior`, the conversion
:meth:`collocated` and (in 3-D) the :meth:`horizontal_grid` helper.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
from jaxtyping import Float

from gridax._src.grid.base import (
    CurvilinearGrid1D,
    CurvilinearGrid2D,
    CurvilinearGrid3D,
    _as_leaf,
)
from gridax._src.pytree import pytree_dataclass


if TYPE_CHECKING:
    from jaxtyping import Array

    from gridax._src.grid.collocated import (
        CartesianAGrid1D,
        CartesianAGrid2D,
        CartesianAGrid3D,
    )
else:
    Array = np.ndarray


def _origin() -> Any:
    """The coordinate of the first interior point, ``None`` for the default."""
    return dataclasses.field(default=None, kw_only=True)


def _collocated(grid: Any, cls: Any) -> Any:
    """The interior T points of a uniform C-grid."""
    fields: dict[str, Any] = {}
    ghost = grid.ghost
    for axis in grid.axes:
        coords = grid.coords(axis)
        fields[f"N{axis}"] = grid._size(axis) - 2 * ghost
        fields[f"_{axis}"] = coords[ghost:-ghost]
        fields[f"_d{axis}"] = _as_leaf(grid._step(axis))
    return cls(**fields, periodic=grid.periodic)


@pytree_dataclass
class CartesianCGrid1D(CurvilinearGrid1D):
    """1-D Cartesian Arakawa C-grid (uniform spacing).

    All field arrays have total shape ``[Nx]``.  The physical interior
    is ``Nx-2`` cells (slice ``[1:-1]``); one ghost cell on each end is
    reserved for boundary conditions.

    Notes:
        Colocation convention (same-index rule)::

            T[i]  cell centre  at   i Δx
            U[i]  east face    at  (i+½) Δx

        The 1-D grid has only T- and U-points (no V/X corners).  Array
        index ``[i]`` encodes the **west** edge of the stencil
        neighbourhood, so ``U[i]`` is the face immediately east of ``T[i]``.

    Examples:
        >>> import gridax
        >>> grid = gridax.CartesianCGrid1D.from_interior(4, 2.0)
        >>> grid.shape
        (6,)
        >>> grid.coords("x").tolist()
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        >>> grid.coords("x", at="U").tolist()
        [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    """

    x0: Float[Array, ""] | None = _origin()

    @classmethod
    def from_interior(cls, nx_interior: int, Lx: float) -> CartesianCGrid1D:
        """Construct grid from interior cell count.

        Args:
            nx_interior: Number of interior (physical) cells.
            Lx: Physical domain length.

        Returns:
            The grid, with one ghost cell on each end.
        """
        return cls(Nx=nx_interior + 2, Lx=_as_leaf(Lx))

    def collocated(self) -> CartesianAGrid1D:
        """The collocated grid of the interior T points.

        ``agrid.staggered().collocated()`` is ``agrid``.

        Returns:
            The collocated grid on the interior T points.
        """
        from gridax._src.grid.collocated import CartesianAGrid1D

        return _collocated(self, CartesianAGrid1D)


@pytree_dataclass
class CartesianCGrid2D(CurvilinearGrid2D):
    """2-D Cartesian Arakawa C-grid (uniform spacing).

    All field arrays have total shape ``[Ny, Nx]``.  The physical
    interior is ``(Ny−2) × (Nx−2)`` (slice ``[1:-1, 1:-1]``); one
    ghost-cell ring on each side is reserved for boundary conditions.

    Notes:
        Colocation convention (same-index rule)::

            T[j, i]  cell centre  at  ( i Δx,  j Δy )
            U[j, i]  east face    at  ((i+½) Δx,  j Δy )
            V[j, i]  north face   at  ( i Δx, (j+½) Δy )
            X[j, i]  NE corner    at  ((i+½) Δx, (j+½) Δy )

        The "same-index" rule means array index ``[j, i]`` encodes the
        **south-west** corner of the stencil neighbourhood::

               X[j,i] ---V[j,i]--- X[j,i+1]
                 |           |           |
               U[j,i]     T[j,i]    U[j,i+1]
                 |           |           |
              X[j-1,i]--V[j-1,i]--X[j-1,i+1]

    Examples:
        >>> import gridax
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 2, 1.0, 1.0)
        >>> grid.shape
        (4, 6)
        >>> grid.coords("x").tolist()
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
        >>> grid.coords("y", at="V").tolist()
        [0.25, 0.75, 1.25, 1.75]
    """

    x0: Float[Array, ""] | None = _origin()
    y0: Float[Array, ""] | None = _origin()

    @classmethod
    def from_interior(
        cls, nx_interior: int, ny_interior: int, Lx: float, Ly: float
    ) -> CartesianCGrid2D:
        """Construct grid from interior cell counts.

        Args:
            nx_interior: Number of interior (physical) cells in x.
            ny_interior: Number of interior (physical) cells in y.
            Lx: Physical domain length in x.
            Ly: Physical domain length in y.

        Returns:
            The grid, with one ghost-cell ring on each side.
        """
        return cls(
            Nx=nx_interior + 2, Ny=ny_interior + 2, Lx=_as_leaf(Lx), Ly=_as_leaf(Ly)
        )

    def collocated(self) -> CartesianAGrid2D:
        """The collocated grid of the interior T points.

        ``agrid.staggered().collocated()`` is ``agrid``.

        Returns:
            The collocated grid on the interior T points.
        """
        from gridax._src.grid.collocated import CartesianAGrid2D

        return _collocated(self, CartesianAGrid2D)


@pytree_dataclass
class CartesianCGrid3D(CurvilinearGrid3D):
    """3-D Cartesian Arakawa C-grid (uniform spacing).

    All field arrays have total shape ``[Nz, Ny, Nx]``.  The physical
    interior is ``(Nz−2) × (Ny−2) × (Nx−2)`` (slice
    ``[1:-1, 1:-1, 1:-1]``); one ghost-cell ring on each side of every
    axis is reserved for boundary conditions.

    The horizontal staggering (T, U, V, X) follows the 2-D convention
    applied independently at each z-level — i.e. ``difference``
    and the other functions act on the ``(y, x)`` plane for fixed ``k``.  The
    vertical axis is **not** staggered within this same-shape array
    convention.  W-point fields (vertical velocity at z-interfaces) use the same
    ``[Nz, Ny, Nx]`` shape, ``w[k]`` on the top face of ``T[k]`` (as
    ``Mask3D.wet(at="W")`` and ``vertical_velocity``).

    Notes:
        Colocation convention (same-index rule, horizontal staggering only)::

            T[k, j, i]  cell centre  at  ( i Δx,  j Δy,  k Δz )
            U[k, j, i]  east face    at  ((i+½) Δx,  j Δy,  k Δz )
            V[k, j, i]  north face   at  ( i Δx, (j+½) Δy,  k Δz )
            X[k, j, i]  NE corner    at  ((i+½) Δx, (j+½) Δy,  k Δz )

        All four point types share the same z-coordinate ``k Δz``;
        W-points at ``(k+½) Δz`` (the top face of ``T[k]``) are stored
        in the same ``[Nz, Ny, Nx]`` shape.

    Examples:
        >>> import gridax
        >>> grid = gridax.CartesianCGrid3D.from_interior(2, 2, 2, 1.0, 1.0, 1.0)
        >>> grid.shape
        (4, 4, 4)
        >>> float(grid.spacing("z"))
        0.5
        >>> grid.horizontal_grid().shape
        (4, 4)
    """

    x0: Float[Array, ""] | None = _origin()
    y0: Float[Array, ""] | None = _origin()
    z0: Float[Array, ""] | None = _origin()

    @classmethod
    def from_interior(
        cls,
        nx_interior: int,
        ny_interior: int,
        nz_interior: int,
        Lx: float,
        Ly: float,
        Lz: float,
    ) -> CartesianCGrid3D:
        """Construct grid from interior cell counts.

        Args:
            nx_interior: Number of interior cells in x.
            ny_interior: Number of interior cells in y.
            nz_interior: Number of interior cells in z.
            Lx: Physical domain length in x.
            Ly: Physical domain length in y.
            Lz: Physical domain length in z.

        Returns:
            The grid, with one ghost-cell ring on each side of every axis.
        """
        return cls(
            Nx=nx_interior + 2,
            Ny=ny_interior + 2,
            Nz=nz_interior + 2,
            Lx=_as_leaf(Lx),
            Ly=_as_leaf(Ly),
            Lz=_as_leaf(Lz),
        )

    def collocated(self) -> CartesianAGrid3D:
        """The collocated grid of the interior T points.

        ``agrid.staggered().collocated()`` is ``agrid``.

        Returns:
            The collocated grid on the interior T points.
        """
        from gridax._src.grid.collocated import CartesianAGrid3D

        return _collocated(self, CartesianAGrid3D)

    def horizontal_grid(self) -> CartesianCGrid2D:
        """Extract the horizontal 2-D grid from this 3-D grid.

        Returns:
            A 2-D grid with the same Nx, Ny, Lx, Ly, origin and ghost ring.
        """
        return CartesianCGrid2D(
            Nx=self.Nx,
            Ny=self.Ny,
            Lx=self.Lx,
            Ly=self.Ly,
            x0=self.x0,
            y0=self.y0,
            ghost=self.ghost,
            periodic=tuple(axis for axis in self.periodic if axis != "z"),
        )
