"""Stencil, interpolation, boundary and mask operators (2-D Cartesian).

Each operator is one Tier-A call. Fields are ``[*batch, Ny, Nx]`` with the
ghost ring included; outputs follow Tier A exactly (interior written, ghost
ring zero, unless the operator fills it).

Staggering is carried by configuration, not checked on the carrier::

    Difference(grid=G, axis="x", src="T", dst="U")      δₓ : T → U
    Interp(grid=G, src="U", dst="T")                     U → T (two-point mean)

The valid ``(axis, src, dst)`` and ``(src, dst)`` sets are those of Tier A
(``difference``, ``interpolate``), so a move added there changes Tier B with
it.
"""

from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from geophysix.rotation import beta_plane
from jaxtyping import Array, Float

from gridax import CartesianCGrid2D, Mask2D
from gridax._src.boundary.fill import BC, fill_ghosts
from gridax._src.operators.calculus import curl, divergence, grad_perp, laplacian
from gridax._src.operators.coriolis import coriolis
from gridax._src.operators.moves import difference, interpolate
from gridax._src.operators.triples import PAIRS, TRIPLES, choose, moved_along
from gridax._src.pipekit.base import FVXOperator, GridOperator, _as_scheme
from gridax._src.stencils.staggered import CENTRED2, check_linear, reads
from gridax.schemes import Adaptive, Scheme


Field = Float[Array, "*batch Ny Nx"]

STAGGERS = ("T", "U", "V", "X")


#: ``(axis, src, dst)`` of the 2-D differences, e.g. ``("x", "T", "U")``.
DIFFERENCES = tuple(sorted(TRIPLES["y", "x"]))
#: ``(src, dst)`` of the 2-D interpolations, e.g. ``("U", "T")``.
INTERPOLATIONS = tuple(sorted(PAIRS["y", "x"]))


def _move_halo(src: str, dst: str, scheme: Scheme, derivative: int) -> int:
    """The points a move reads on either side, along the axes it moves along."""
    return max(
        abs(k)
        for _, side in moved_along(src, dst)
        for k in reads(_inner(scheme), side, derivative)[1]
    )


def _inner(scheme: Scheme) -> Scheme:
    """The scheme an adaptive scheme wraps, or the scheme itself."""
    return scheme.scheme if isinstance(scheme, Adaptive) else scheme


class Difference(GridOperator):
    """Difference between staggered points, ``δ / Δ``.

    ``axis="x", src="T", dst="U"``: δₓh[j, i+½] = (h[j, i+1] − h[j, i]) / Δx.

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        axis: Difference direction, ``"x"`` or ``"y"``.
        src: Source stagger, one of ``"T"``, ``"U"``, ``"V"`` or ``"X"``; see
            `DIFFERENCES` for the valid triples.
        dst: Destination stagger, one of ``"T"``, ``"U"``, ``"V"`` or ``"X"``;
            see `DIFFERENCES` for the valid triples.
        scheme: As in `gridax.difference`, or its JSON config, e.g.
            ``{"name": "Centred", "order": 4}``. ``Centred(2)`` by default.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Difference
        >>> G = (4, 4, 1.0, 1.0)
        >>> dx = Difference(grid=G, axis="x", src="T", dst="U")
        >>> h = np.tile(np.arange(6.0), (6, 1))  # h rises by 1 per cell
        >>> bool(np.allclose(dx(h)[1:-1, 1:-1], 1.0 / 0.25))
        True
        >>> dy = Difference(grid=G, axis="y", src="U", dst="X")
        >>> bool(np.allclose(dy(np.ones((6, 6)))[1:-1, 1:-1], 0.0))
        True
        >>> Difference(
        ...     grid=G, axis="x", src="T", dst="V"
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: difference
    """

    axis: str = eqx.field(static=True, kw_only=True)
    src: str = eqx.field(static=True, kw_only=True)
    dst: str = eqx.field(static=True, kw_only=True)
    scheme: Scheme = eqx.field(
        static=True, kw_only=True, default=CENTRED2, converter=_as_scheme
    )

    def __check_init__(self) -> None:
        choose("difference", (self.axis, self.src, self.dst), TRIPLES["y", "x"])
        check_linear(self.scheme)

    @property
    def halo(self) -> int:
        """The points on either side that the stencil reads."""
        return _move_halo(self.src, self.dst, self.scheme, 1)

    def _apply(self, x: Field) -> Field:
        return difference(
            x,
            self.grid,
            axis=self.axis,
            src=self.src,
            dst=self.dst,
            scheme=self.scheme,
        )


class Divergence(GridOperator):
    """∇·(u, v) at T-points: δₓu / Δx + δ_y v / Δy.  ``(U, V) → T``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Divergence
        >>> G = (4, 4, 1.0, 1.0)
        >>> u = np.tile(np.arange(6.0), (6, 1))  # u rises by 1 per cell
        >>> div = Divergence(grid=G)(u, np.zeros((6, 6)))
        >>> bool(np.allclose(div[1:-1, 1:-1], 1.0 / 0.25))
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return divergence(u, v, self.grid)


class Curl(GridOperator):
    """Relative vorticity ζ = δₓv / Δx − δ_y u / Δy at X-points.  ``(U, V) → X``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Curl
        >>> G = (4, 4, 1.0, 1.0)
        >>> v = np.tile(np.arange(6.0), (6, 1))  # v rises by 1 per cell
        >>> zeta = Curl(grid=G)(np.zeros((6, 6)), v)
        >>> bool(np.allclose(zeta[1:-1, 1:-1], 1.0 / 0.25))
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return curl(u, v, self.grid)


class Laplacian(GridOperator):
    """Five-point Laplacian ∇²h at T-points.  ``T → T``.

    ∇²h[j, i] = (h[j, i+1] − 2h[j, i] + h[j, i−1]) / Δx² + (h[j+1, i] − 2h[j, i] +
    h[j−1, i]) / Δy²

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Laplacian
        >>> G = (4, 4, 1.0, 1.0)
        >>> h = np.tile(np.arange(6.0) ** 2, (6, 1))  # h = x² in cell units
        >>> lap = Laplacian(grid=G)(h)
        >>> bool(np.allclose(lap[1:-1, 1:-1], 2.0 / 0.25**2))
        True
    """

    def _apply(self, h: Field) -> Field:
        return laplacian(h, self.grid)


class GradPerp(GridOperator):
    """Rotated gradient (u, v) = (−∂_y ψ, ∂ₓψ) of a streamfunction.  ``T → (U, V)``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import GradPerp
        >>> G = (4, 4, 1.0, 1.0)
        >>> psi = np.tile(np.arange(6.0)[:, None], (1, 6))  # psi rises in y
        >>> u, v = GradPerp(grid=G)(psi)
        >>> (
        ...     bool(np.allclose(u[1:-1, 1:-1], -4.0)),
        ...     bool(np.allclose(v[1:-1, 1:-1], 0.0)),
        ... )
        (True, True)
    """

    def _apply(self, psi: Field) -> tuple[Field, Field]:
        return grad_perp(psi, self.grid, at="T")


class Interp(GridOperator):
    """Interpolation between staggered points (a two- or four-point mean).

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        src: Source stagger, one of ``"T"``, ``"U"``, ``"V"`` or ``"X"``; see
            `INTERPOLATIONS`.
        dst: Destination stagger, one of ``"T"``, ``"U"``, ``"V"`` or ``"X"``;
            see `INTERPOLATIONS`.
        scheme: As in `gridax.interpolate`, or its JSON config. ``Centred(2)``
            by default.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Interp
        >>> G = (4, 4, 1.0, 1.0)
        >>> to_t = Interp(grid=G, src="U", dst="T")
        >>> bool(np.allclose(to_t(np.ones((6, 6)))[1:-1, 1:-1], 1.0))
        True
    """

    src: str = eqx.field(static=True, kw_only=True)
    dst: str = eqx.field(static=True, kw_only=True)
    scheme: Scheme = eqx.field(
        static=True, kw_only=True, default=CENTRED2, converter=_as_scheme
    )

    def __check_init__(self) -> None:
        choose("interpolation", (self.src, self.dst), PAIRS["y", "x"])
        check_linear(self.scheme)

    @property
    def halo(self) -> int:
        """The points on either side that the stencil reads."""
        return _move_halo(self.src, self.dst, self.scheme, 0)

    def _apply(self, x: Field) -> Field:
        return interpolate(x, self.grid, src=self.src, dst=self.dst, scheme=self.scheme)


class Coriolis(GridOperator):
    """Coriolis tendencies on a β-plane, ``(U, V) → (U, V)``.

    f = f₀ + β (y − y₀) at T-points, ghost ring included (y = j Δy), then
    ``gridax.coriolis``: (+f v̄ at U, −f ū at V), energy conserving.
    ``f0`` and ``beta`` are learnable leaves.

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        f0: Reference Coriolis parameter.
        beta: Meridional gradient ∂f/∂y.
        y0: Reference latitude coordinate; ``None`` uses the mean of the
            T-point y coordinates.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Coriolis
        >>> G = (4, 4, 1.0, 1.0)
        >>> du, dv = Coriolis(grid=G, f0=1.0)(np.zeros((6, 6)), np.ones((6, 6)))
        >>> (
        ...     bool(np.allclose(du[1:-1, 1:-1], 1.0)),
        ...     bool(np.allclose(dv[1:-1, 1:-1], 0.0)),
        ... )
        (True, True)
    """

    f0: jax.Array = eqx.field(converter=jnp.asarray, kw_only=True)
    beta: jax.Array = eqx.field(converter=jnp.asarray, default=0.0, kw_only=True)
    y0: float | None = eqx.field(static=True, default=None, kw_only=True)

    def coriolis_parameter(self, dtype: Any = None) -> Float[Array, "Ny Nx"]:
        """f at the T-points of the grid, ghost ring included."""
        g = self.grid
        # T[j] sits at y = j Δy
        y = jnp.asarray(g.coords("y"), dtype=dtype)
        Y = jnp.broadcast_to(y[:, None], (g.Ny, g.Nx))
        # f = f₀ + β (y - y₀), with y₀ the mean T-point y when unset
        y0 = jnp.mean(Y) if self.y0 is None else self.y0
        return beta_plane(Y, f0=self.f0, beta=self.beta, y0=y0)

    def _apply(self, u: Field, v: Field) -> tuple[Field, Field]:
        f = self.coriolis_parameter(jnp.result_type(u, v))
        return coriolis(u, v, self.grid, f=f)


_WALL = BC.wall_normal()

#: ``kind -> boundary condition`` of `FillGhosts`.
GHOST_FILLERS: dict[str, BC] = {
    "periodic": BC.periodic(),
    "zero": BC.zero(),
    "no_flux": BC.no_flux(),
    "no_slip": _WALL | BC.wall_tangential(slip="no"),
    "free_slip": _WALL | BC.wall_tangential(slip="free"),
}


class FillGhosts(FVXOperator):
    """Fill the ghost ring with a boundary condition.  ``x → x``.

    Attributes:
        kind: One of `GHOST_FILLERS`: ``periodic``, ``zero`` (the value),
            ``no_flux`` (a tracer), ``no_slip`` or ``free_slip`` (a velocity).
        stagger: The point of the field, one of ``"T"``, ``"U"``, ``"V"`` or
            ``"X"``; it says where the wall is.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import FillGhosts
        >>> h = np.tile(np.arange(6.0), (6, 1))  # interior columns 1 to 4
        >>> FillGhosts(kind="periodic")(h)[2].tolist()
        [4.0, 1.0, 2.0, 3.0, 4.0, 1.0]
        >>> FillGhosts(kind="zero")(h)[2].tolist()  # the wall value is zero
        [-1.0, 1.0, 2.0, 3.0, 4.0, -4.0]
        >>> FillGhosts(kind="reflect")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: kind
    """

    kind: str = eqx.field(static=True)
    stagger: str = eqx.field(static=True, default="T")

    def __check_init__(self) -> None:
        if self.kind not in GHOST_FILLERS:
            raise ValueError(
                f"kind {self.kind!r} is not available; valid: {sorted(GHOST_FILLERS)}"
            )
        if self.stagger not in STAGGERS:
            raise ValueError(
                f"stagger {self.stagger!r} is not available; valid: {list(STAGGERS)}"
            )

    @property
    def halo(self) -> int:
        """1: on a patch it writes a wall where there is none."""
        return 1

    def _apply(self, x: Field) -> Field:
        # none of these reads a spacing, so any grid of the shape will do
        ny, nx = x.shape[-2:]
        grid = CartesianCGrid2D.from_interior(nx - 2, ny - 2, nx - 2, ny - 2)
        return fill_ghosts(x, grid, GHOST_FILLERS[self.kind], stagger=self.stagger)


#: ``stagger -> kind`` of the wet points `ApplyMask` keeps (contract 3).
MASK_KINDS = {"T": "default", "U": "default", "V": "default", "X": "strict"}


class ApplyMask(FVXOperator):
    """Zero a field on the dry points of its stagger (``jnp.where``, NaN-safe).

    The mask is an array-holding module, so the config has no JSON form:
    the operator is ``forbid_in_yaml`` and persists through
    ``serialize_weights`` / ``with_weights``.

    Attributes:
        mask: Land / ocean mask, a `Mask2D`.
        stagger: Which wet mask to apply, one of ``"T"``, ``"U"``, ``"V"`` or
            ``"X"``: T → ``mask.wet()``, U → ``mask.wet(at="U")``, V →
            ``mask.wet(at="V")``, X → ``mask.wet(at="X", kind="strict")``.

    Examples:
        >>> import numpy as np
        >>> from gridax import Mask2D
        >>> from gridax.pipekit import ApplyMask
        >>> wet = np.ones((6, 6), bool)
        >>> wet[2, 2] = False  # one dry cell
        >>> op = ApplyMask(mask=Mask2D.from_mask(wet))
        >>> op(np.ones((6, 6), np.float32))[2].tolist()
        [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    """

    forbid_in_yaml: ClassVar[bool] = True

    mask: Mask2D
    stagger: str = eqx.field(static=True, default="T")

    def __check_init__(self) -> None:
        if self.stagger not in MASK_KINDS:
            raise ValueError(
                f"stagger {self.stagger!r} is not available; valid: {list(STAGGERS)}"
            )

    def _apply(self, x: Field) -> Field:
        wet = self.mask.wet(at=self.stagger, kind=MASK_KINDS[self.stagger])
        return jnp.where(wet, x, jnp.zeros((), x.dtype))


class Pick(FVXOperator):
    """Select one output of a tuple-valued node: ``(a, b, …) → [index]``.

    Attributes:
        index: Position to select.

    Examples:
        >>> from gridax.pipekit import Pick
        >>> Pick(index=1)((1.0, 2.0))
        2.0
    """

    index: int = eqx.field(static=True)

    def _apply(self, xs: tuple[Any, ...]) -> Any:
        return xs[self.index]


class LinComb(FVXOperator):
    """Linear combination y = ∑ᵢ cᵢ xᵢ (coefficients are learnable leaves).

    Attributes:
        coeffs: ``[n]`` coefficients, one per input.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import LinComb
        >>> op = LinComb(coeffs=np.array([1.0, 2.0]))
        >>> op(np.ones(3), np.ones(3)).tolist()
        [3.0, 3.0, 3.0]
        >>> op(np.ones(3))  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: LinComb
    """

    coeffs: jax.Array = eqx.field(converter=jnp.asarray)

    def _apply(self, *xs: Field) -> Field:
        if len(xs) != self.coeffs.shape[0]:
            raise ValueError(
                f"LinComb has {self.coeffs.shape[0]} coefficients, got {len(xs)} inputs"
            )
        total: Any = sum(c * x for c, x in zip(self.coeffs, xs, strict=True))
        return total
