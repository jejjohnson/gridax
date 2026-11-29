"""Base classes and helpers for the `gridax.pipekit` operator layer.

Two tiers, as in geotoolz::

    Tier A  finitevolX primitives        difference(h, G, axis="x", src="T", dst="U")
            arrays in, arrays out;       pure function
            no config, no carrier
                    │
                    ▼
    Tier B  pipekit Operators            Difference(grid=G, axis="x", src="T", dst="U")
            JSON config, eqx.Module      composes in pipekit Sequential / Graph,
            leaves, `|` composition      runs under jit / grad / vmap

A Tier-B operator holds its `CartesianCGrid2D` as a pytree field: the grid's
sizes are static and its extents are array leaves, so it crosses ``jit`` with
the operator. In the JSON config (``op.state`` / ``Operator.from_state``) it
is the argument list of `CartesianCGrid2D.from_interior`.

Fields are ``[*batch, Ny, Nx]``: the 2-D Tier-A operators broadcast over
leading axes themselves (finitevolX #386), so Tier B calls them directly.
`over_leading` lifts a Tier-A function that is still 2-D only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
from typing import Any

import equinox as eqx
import jax
from jaxtyping import Array
from pipekit_jax import JaxOperator

from gridax import CartesianCGrid2D, schemes
from gridax.schemes import Scheme


def _as_grid(spec: Sequence[Any] | CartesianCGrid2D) -> CartesianCGrid2D:
    """The grid of an operator, from a grid or from its JSON config.

    Args:
        spec: A grid, or the four arguments of `CartesianCGrid2D.from_interior`
            in order: the interior cell counts in x and y, then the domain
            extents Lx and Ly. A list after a JSON round trip is accepted.

    Returns:
        The grid, as a `CartesianCGrid2D`.

    Raises:
        ValueError: If ``spec`` does not have four entries or a count is not
            positive.
    """
    if isinstance(spec, CartesianCGrid2D):
        return spec
    if len(spec) != 4:
        raise ValueError(
            f"grid must be a CartesianCGrid2D or (nx_interior, ny_interior, Lx, Ly),"
            f" got {spec!r}"
        )
    nx, ny, lx, ly = spec
    if int(nx) < 1 or int(ny) < 1:
        raise ValueError(f"grid needs positive cell counts, got {spec!r}")
    return CartesianCGrid2D.from_interior(int(nx), int(ny), lx, ly)


def _as_scheme(spec: Scheme | dict[str, Any]) -> Scheme:
    """The scheme of an operator, from a scheme or from its JSON config."""
    if isinstance(spec, Scheme):
        return spec
    arguments = dict(spec)
    cls = getattr(schemes, arguments.pop("name"))
    if "scheme" in arguments:
        arguments["scheme"] = _as_scheme(arguments["scheme"])
    return cls(**arguments)


def _scheme_config(scheme: Scheme) -> dict[str, Any]:
    """The JSON config of a scheme: its name and its arguments."""
    arguments = {
        name: _scheme_config(value) if isinstance(value, Scheme) else value
        for name, value in vars(scheme).items()
        if value is not None
    }
    return {"name": type(scheme).__name__, **arguments}


def over_leading(fn: Callable[..., Any], core_ndim: int = 2) -> Callable[..., Any]:
    """Lift ``fn`` on ``[*core]`` arrays to ``[*batch, *core]`` arrays.

    Every input shares the same leading shape; it is flattened to one axis,
    ``jax.vmap(fn)`` maps over it, and every output array gets the leading
    shape back::

        x : [T, E, Ny, Nx] ─reshape─► [T·E, Ny, Nx] ─vmap fn─► [T·E, …] ─reshape─► [T,
            E, …]

    Only needed for Tier-A functions that are still 2-D only; the 2-D
    Cartesian operators take ``[*batch, Ny, Nx]`` natively.

    Args:
        fn: Function of positional arrays with ``core_ndim`` trailing axes
            each; it may return an array or a pytree of arrays.
        core_ndim: Number of trailing axes ``fn`` consumes (2 for ``[Ny, Nx]``).

    Returns:
        ``fn`` lifted over any number of leading axes (zero included).

    Raises:
        ValueError: If the inputs disagree on their leading shape.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import over_leading
        >>> total = over_leading(lambda h: h.sum())
        >>> total(np.ones((2, 3, 4, 4))).tolist()
        [[16.0, 16.0, 16.0], [16.0, 16.0, 16.0]]
        >>> total(np.ones((4, 4))).tolist()
        16.0
    """

    @functools.wraps(fn)
    def lifted(*xs: Array) -> Any:
        leads = {tuple(x.shape[: x.ndim - core_ndim]) for x in xs}
        if len(leads) != 1:
            raise ValueError(f"inputs have different leading shapes: {sorted(leads)}")
        (lead,) = leads
        if not lead:
            return fn(*xs)
        flat = [x.reshape(-1, *x.shape[x.ndim - core_ndim :]) for x in xs]
        out = jax.vmap(fn)(*flat)
        return jax.tree.map(lambda y: y.reshape(*lead, *y.shape[1:]), out)

    return lifted


class FVXOperator(JaxOperator):
    """Base for finitevolX pipekit operators.

    A `pipekit_jax.JaxOperator` (pipekit ``Operator`` + ``eqx.Module``):
    config fields are ``eqx.field(static=True)``, learnable coefficients
    are leaves with ``converter=jnp.asarray``, and ``_apply`` maps fields
    ``[*batch, Ny, Nx]`` to fields.

    Examples:
        >>> from gridax.pipekit import FVXOperator, Pick
        >>> isinstance(Pick(index=0), FVXOperator)
        True
        >>> Pick(index=0).halo
        0
    """

    @property
    def halo(self) -> int:
        """The cells around a point that its result reads: 0, point by point."""
        return 0


class GridOperator(FVXOperator):
    """An `FVXOperator` on a 2-D Cartesian C-grid.

    Attributes:
        grid: The grid, as a `CartesianCGrid2D`; ``(nx_interior, ny_interior,
            Lx, Ly)`` (a list after a JSON round trip) is converted on
            construction.

    Examples:
        >>> from gridax.pipekit import GridOperator, Laplacian
        >>> op = Laplacian(grid=(4, 4, 1.0, 1.0))
        >>> isinstance(op, GridOperator), op.grid.Nx, op.grid.Ny
        (True, 6, 6)
        >>> op.halo
        1
    """

    grid: CartesianCGrid2D = eqx.field(converter=_as_grid)

    @property
    def halo(self) -> int:
        """The cells around a point that its result reads: 1, a one-cell stencil.

        An operator that reads further says so.
        """
        return 1

    def get_config(self) -> dict[str, Any]:
        """The constructor config, with the grid as ``from_interior``'s arguments."""
        grid = self.grid
        ring = 2 * grid.ghost
        spec = (grid.Nx - ring, grid.Ny - ring, float(grid.Lx), float(grid.Ly))
        config = {
            name: _scheme_config(value) if isinstance(value, Scheme) else value
            for name, value in super().get_config().items()
        }
        return {**config, "grid": spec}
