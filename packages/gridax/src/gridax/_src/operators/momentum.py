"""The vortex force: `vortex_force`, `advect_momentum` and `pv_flux`.

The vector-invariant form of momentum advection:

    du/dt|adv[j, i+½] = +(ζ v)[j, i+½] - ∂K/∂x[j, i+½]
    dv/dt|adv[j+½, i] = -(ζ u)[j+½, i] - ∂K/∂y[j+½, i]

with ``ζ = ∂v/∂x - ∂u/∂y`` at X and ``K = ½(ū² + v̄²)`` at T. The products of
the vorticity and the velocity have two discrete forms, after Sadourny (1975),
"The dynamics of finite-difference models of the shallow-water equations", J.
Atmos. Sci., 32, 680–689: multiplied at the corners and averaged to the faces
(``"energy"``), or averaged to the faces and multiplied there
(``"enstrophy"``). For non-divergent flow each conserves what it is named after.
The third form, ``"arakawa_lamb"``, after Arakawa and Lamb (1981), "A potential
enstrophy and energy conserving scheme for the shallow water equations", Mon.
Wea. Rev., 109, 18–36, conserves both, for divergent flow too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import namespace_of, set_at

from gridax._src.api import grid_dispatch
from gridax._src.fields.located import located
from gridax._src.grid import (
    CartesianCGrid2D,
    CartesianCGrid3D,
    SphericalCGrid2D,
    SphericalCGrid3D,
)
from gridax._src.operators._ghost import interior
from gridax._src.operators._utils import (
    _metric_like,
    _safe_div_cos,
    _spacing,
    without_dry,
)
from gridax._src.operators.calculus import _levels, curl
from gridax._src.operators.diagnostics import kinetic_energy
from gridax._src.operators.moves import difference, interpolate


if TYPE_CHECKING:
    from jaxtyping import Array
else:
    Array = np.ndarray

__all__ = ["advect_momentum", "pv_flux", "vortex_force"]

Form = Literal["energy", "enstrophy", "blend"]
Force = Literal["energy", "enstrophy", "arakawa_lamb"]

#: The weight of the energy form in the blend.
BLEND = 1.0 / 3.0


def _check_form(form: str, forms: tuple[str, ...]) -> None:
    """The check that ``form`` is one of ``forms``, else a ``ValueError``.

    Raises:
        ValueError: If ``form`` is not one of ``forms``.
    """
    if form not in forms:
        names = ", ".join(map(repr, forms[:-1]))
        raise ValueError(f"form must be {names} or {forms[-1]!r}, got {form!r}")


@grid_dispatch
@located(("U", "V"), u="U", v="V")
def advect_momentum(
    u: Float[Array, "..."],
    v: Float[Array, "..."],
    grid: Any,
    *,
    form: Form | Force = "energy",
    mask: Any = None,
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """The advection of momentum in vector-invariant form, at U and V.

    ``du = (ζ v) - δₓK`` and ``dv = -(ζ u) - δ_y K``, with the vorticity ``ζ`` at
    X (:func:`curl`), ``K = ½(ū² + v̄²)`` at T and the products of ``form``. A
    3-D grid is a stack of levels.

    Args:
        u: The velocity, at U and V.
        v: The velocity, at U and V.
        grid: A 2-D or 3-D C-grid.
        form: Multiply the vorticity and the velocity at the corners, or on the
            faces; ``"blend"`` is a third of the first and two thirds of the
            second, and conserves neither. ``"arakawa_lamb"`` is the scheme of
            :func:`vortex_force`, with the kinetic energy that matches it,
            ``K = ½(u²‾ + v²‾)`` (:func:`kinetic_energy`).
        mask: The wet cells. The tendencies are zero on dry faces. On a 2-D grid the
            intermediate fields are too.

    Returns:
        ``(du, dv)``, at U and V, zero on the two outer rings.

    Raises:
        ValueError: If ``form`` is unknown.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(6, 6, 6.0, 6.0)
        >>> u = np.broadcast_to(grid.coords("x", at="U"), grid.shape)
        >>> du, dv = gridax.advect_momentum(u, 0.0 * u, grid)
        >>> (-du[3, 2:-2]).tolist()  # u ∂u/∂x = x
        [2.5, 3.5, 4.5, 5.5]
    """
    _check_form(form, ("energy", "enstrophy", "blend", "arakawa_lamb"))
    return advect_momentum._impl(grid, u, v, form=form, mask=mask)


@grid_dispatch
@located(("U", "V"), q="X", u="U", v="V")
def vortex_force(
    q: Float[Array, "..."],
    u: Float[Array, "..."],
    v: Float[Array, "..."],
    grid: Any,
    *,
    form: Force = "energy",
    mask: Any = None,
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """The vortex force, ``(+q v, -q u)``, at U and V.

    The rotation term of the vector-invariant momentum equations: with ``q`` the
    potential vorticity ``(ζ + f)/h`` and the mass fluxes ``h u``, ``h v`` for
    the shallow-water equations, or with ``q = ζ`` and the velocity. A 3-D grid
    is a stack of levels.

    ``form="energy"`` multiplies at the corners and averages to the faces,
    ``"enstrophy"`` averages to the faces and multiplies there (Sadourny 1975).
    ``"arakawa_lamb"`` (Arakawa and Lamb 1981) takes six products for a face,
    with weights that are sums of ``q``::

        du[j, i+½] = α V[j+½, i+1] + β V[j+½, i] + γ V[j−½, i]
                     + δ V[j−½, i+1] - ε[j, i+1] U[j, i+3/2] + ε[j, i] U[j, i−½]

    and so for ``dv``. It conserves the total energy and the potential
    enstrophy, for divergent flow too, if ``u`` and ``v`` are mass fluxes with
    the thickness averaged to the faces, the kinetic energy is that of
    :func:`kinetic_energy`, and ``q`` is ``ζ + f`` over the mean thickness of
    the four cells.

    Args:
        q: The vorticity, at X. The corners of the ghost ring are read.
        u: The velocity or the mass flux, at U and V.
        v: The velocity or the mass flux, at U and V.
        grid: A 2-D or 3-D C-grid, Cartesian or spherical. The metric enters
            ``"arakawa_lamb"`` only.
        form: See above.
        mask: The wet cells. The fluxes are zero on dry faces, and so is the force.

    Returns:
        ``(du, dv)``, at U and V, with a zero ghost ring.

    Raises:
        ValueError: If ``form`` is unknown.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> q, v = 2.0 * np.ones(grid.shape), 3.0 * np.ones(grid.shape)
        >>> du, dv = gridax.vortex_force(q, 0.0 * v, v, grid, form="arakawa_lamb")
        >>> du[2].round(12).tolist()
        [0.0, 6.0, 6.0, 6.0, 6.0, 0.0]
    """
    _check_form(form, ("energy", "enstrophy", "arakawa_lamb"))
    return vortex_force._impl(grid, q, u, v, form=form, mask=mask)


@grid_dispatch
@located(("U", "V"), q="X", u="U", v="V")
def pv_flux(
    q: Float[Array, "..."],
    u: Float[Array, "..."],
    v: Float[Array, "..."],
    grid: Any,
    *,
    form: Form = "energy",
    alpha: float = BLEND,
    mask: Any = None,
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """The flux of a vorticity by a velocity, ``(q u, q v)``, at U and V.

    ``form="energy"`` multiplies at the corners and averages to the faces::

        qu[j, i+½] = ½ (q ū[j+½, i+½] + q ū[j−½, i+½])

    ``"enstrophy"`` averages and then multiplies, ``qu = q̄ u``, and ``"blend"``
    is ``alpha`` of the first and ``1 - alpha`` of the second. The names are for
    the vortex force, where the transports are the cross components averaged to
    each face (:func:`advect_momentum`). The blend is not the scheme of Arakawa
    and Lamb (1981).

    Args:
        q: The (potential) vorticity, at X. The corners of the ghost ring on the
            south and west are read.
        u: The velocity or the mass flux, at U and V.
        v: The velocity or the mass flux, at U and V.
        grid: A 2-D C-grid. The metric does not enter.
        form: See above.
        alpha: The weight α of the energy form in the blend.
        mask: The wet cells. Dry interior corners carry no product, and the fluxes
            are zero on dry faces.

    Returns:
        ``(qu, qv)``, at U and V, with a zero ghost ring.

    Raises:
        ValueError: If ``form`` is unknown.

    Examples:
        >>> import gridax, numpy as np
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> q, u = 2.0 * np.ones(grid.shape), 3.0 * np.ones(grid.shape)
        >>> qu, qv = gridax.pv_flux(q, u, u, grid)
        >>> qu[2].tolist()
        [0.0, 6.0, 6.0, 6.0, 6.0, 0.0]
    """
    _check_form(form, ("energy", "enstrophy", "blend"))
    return pv_flux._impl(grid, q, u, v, form=form, alpha=alpha, mask=mask)


# ----------------------------------------------------------------------

_C = (..., slice(1, -1), slice(1, -1))
_CC = (..., slice(2, -2), slice(2, -2))


@pv_flux.register(CartesianCGrid2D)
@pv_flux.register(SphericalCGrid2D)
def _pv_flux(
    grid: Any, q: Any, u: Any, v: Any, *, form: str, alpha: float, mask: Any
) -> tuple[Any, Any]:
    """The flux ``(q u, q v)`` at U and V on a 2-D C-grid, by ``form``.

    ``"energy"`` multiplies at the corners and averages to the faces. ``"enstrophy"``
    averages to the faces and multiplies there, qu = q̄ u. ``"blend"`` is ``alpha`` of
    the first and 1 − alpha of the second.
    """
    q, u, v = (without_dry(x, mask, at, 2) for x, at in ((q, "X"), (u, "U"), (v, "V")))
    if form != "enstrophy":
        energy = _corner_product(q, u, v, mask)
        if form == "energy":
            return energy
    q_on_u = interpolate(q, grid, src="X", dst="U", mask=mask)
    q_on_v = interpolate(q, grid, src="X", dst="V", mask=mask)
    # qu[j, i+½] = q̄ʸ u,  qv[j+½, i] = q̄ˣ v
    enstrophy = (interior(q_on_u[_C] * u[_C], u), interior(q_on_v[_C] * v[_C], v))
    if form == "enstrophy":
        return enstrophy
    qu, qv = (
        alpha * e + (1.0 - alpha) * s for e, s in zip(energy, enstrophy, strict=True)
    )
    return qu, qv


def _corner_product(q: Any, u: Any, v: Any, mask: Any) -> tuple[Any, Any]:
    """The energy form: multiply at X, then average to the faces.

    The products are formed on the full arrays, so the first interior row and
    column average with the south and west ghost corners of the caller.
    """
    xp = namespace_of(q, u, v)
    # pu[j+½, i+½] = q ½ (u[j, i+½] + u[j+1, i+½]),   [Ny-1, Nx]
    pu = q[..., :-1, :] * (0.5 * (u[..., :-1, :] + u[..., 1:, :]))
    # pv[j+½, i+½] = q ½ (v[j+½, i] + v[j+½, i+1]),   [Ny, Nx-1]
    pv = q[..., :, :-1] * (0.5 * (v[..., :, :-1] + v[..., :, 1:]))
    if mask is not None:
        wet = xp.asarray(mask.wet(at="X", kind="strict"), dtype=bool)
        # the ghost corners are the caller's, dry or not
        keep = set_at(xp.ones_like(wet), _C, wet[_C])
        pu = xp.where(keep[..., :-1, :], pu, 0.0)
        pv = xp.where(keep[..., :, :-1], pv, 0.0)
    # qu[j, i+½] = ½ (pu[j+½, i+½] + pu[j-½, i+½])
    qu = interior(0.5 * (pu[..., 1:, 1:-1] + pu[..., :-1, 1:-1]), u)
    # qv[j+½, i] = ½ (pv[j+½, i+½] + pv[j+½, i-½])
    qv = interior(0.5 * (pv[..., 1:-1, 1:] + pv[..., 1:-1, :-1]), v)
    if mask is None:
        return qu, qv
    return qu * mask.wet(at="U"), qv * mask.wet(at="V")


@vortex_force.register(CartesianCGrid2D)
@vortex_force.register(SphericalCGrid2D)
@vortex_force.register(CartesianCGrid3D)
@vortex_force.register(SphericalCGrid3D)
def _vortex_force(
    grid: Any, q: Any, u: Any, v: Any, *, form: str, mask: Any
) -> tuple[Any, Any]:
    """The vortex force (+q v, −q u) at U and V on a 2-D or 3-D C-grid.

    ``"energy"`` multiplies at the corners and averages to the faces, ``"enstrophy"``
    averages and then multiplies, and ``"arakawa_lamb"`` is ``_arakawa_lamb``.
    """
    xp = namespace_of(q, u, v)
    rank = len(grid.axes)
    q, u, v = (
        without_dry(x, mask, at, rank) for x, at in ((q, "X"), (u, "U"), (v, "V"))
    )
    like_u, like_v = u, v
    q, u, v = (_levels(grid, x) for x in (q, u, v))
    if form == "arakawa_lamb":
        du, dv = _arakawa_lamb(grid, q, u, v)
    elif form == "energy":
        # q v̄ and q ū at X, averaged to U and V;  X rows / cols 0 .. N-2
        v_x = 0.5 * (v[..., :-1, :-1] + v[..., :-1, 1:])
        u_x = 0.5 * (u[..., :-1, :-1] + u[..., 1:, :-1])
        qx = q[..., :-1, :-1]
        zv, zu = qx * v_x, qx * u_x
        du = 0.5 * (zv[..., 1:, 1:] + zv[..., :-1, 1:])
        dv = -0.5 * (zu[..., 1:, 1:] + zu[..., 1:, :-1])
    else:
        # q̄ʸ v̄ˣʸ at U, q̄ˣ ūˣʸ at V
        c, e, w = slice(1, -1), slice(2, None), slice(None, -2)
        v_u = v[..., c, c] + v[..., w, c] + v[..., c, e] + v[..., w, e]
        u_v = u[..., c, c] + u[..., c, w] + u[..., e, c] + u[..., e, w]
        du = 0.5 * (q[..., c, c] + q[..., w, c]) * (0.25 * v_u)
        dv = -0.5 * (q[..., c, c] + q[..., c, w]) * (0.25 * u_v)
    du, dv = interior(du, like_u), interior(dv, like_v)
    if mask is None:
        return du, dv
    return xp.where(mask.wet(at="U"), du, 0.0), xp.where(mask.wet(at="V"), dv, 0.0)


def _arakawa_lamb(grid: Any, q: Any, u: Any, v: Any) -> tuple[Any, Any]:
    """The scheme of Arakawa and Lamb (1981), on the interior.

    With the transports ``U Δy`` and ``V Δx``, and ``du Δx`` and ``dv Δy`` for the
    tendencies, the identities hold on a sphere too.
    """
    sphere = isinstance(grid, SphericalCGrid2D | SphericalCGrid3D)
    if sphere:
        dy = _metric_like(grid.R * grid.dlat, u)
        v = v * _metric_like(grid.spacing("x", at="V"), v)
        u = u * dy
    else:
        dx, dy = _spacing(grid, "x", v), _spacing(grid, "y", u)
        u, v = u * dy, v * dx
    c, p, m = slice(1, -1), slice(2, None), slice(None, -2)
    # the weights of a face, from the corners at its ends and beside them; the
    # sums of q are over 24. At the U face: n, s its ends, (nw, sw) and (ne, se)
    n, s_, ne, se, nw, sw = (
        q[..., c, c],
        q[..., m, c],
        q[..., c, p],
        q[..., m, p],
        q[..., c, m],
        q[..., m, m],
    )
    du = (
        # alpha V[j+½, i+1]
        (2.0 * ne + n + 2.0 * s_ + se) * v[..., c, p]
        # beta V[j+½, i]
        + (n + 2.0 * nw + sw + 2.0 * s_) * v[..., c, c]
        # gamma V[j-½, i]
        + (2.0 * n + nw + 2.0 * sw + s_) * v[..., m, c]
        # delta V[j-½, i+1]
        + (ne + 2.0 * n + s_ + 2.0 * se) * v[..., m, p]
        # eps[j, i+1] U[j, i+3/2]
        - (ne + n - s_ - se) * u[..., c, p]
        # eps[j, i] U[j, i-½]
        + (n + nw - sw - s_) * u[..., c, m]
    ) / 24.0
    # at the V face: e, w its ends, (ne, nw) above and (se, sw) below
    e, w_, ne, nw, se, sw = (
        q[..., c, c],
        q[..., c, m],
        q[..., p, c],
        q[..., p, m],
        q[..., m, c],
        q[..., m, m],
    )
    dv = (
        -(
            # gamma U[j+1, i+½]
            (2.0 * ne + nw + 2.0 * w_ + e) * u[..., p, c]
            # delta U[j+1, i-½]
            + (ne + 2.0 * nw + w_ + 2.0 * e) * u[..., p, m]
            # alpha U[j, i-½]
            + (2.0 * e + w_ + 2.0 * sw + se) * u[..., c, m]
            # beta U[j, i+½]
            + (e + 2.0 * w_ + sw + 2.0 * se) * u[..., c, c]
            # phi[j+1, i] V[j+3/2, i]
            + (nw + w_ - ne - e) * v[..., p, c]
            # phi[j, i] V[j-½, i]
            - (w_ + sw - e - se) * v[..., m, c]
        )
        / 24.0
    )
    if sphere:
        cos = _metric_like(grid._cos_lat("U"), du)[c, c]
        du = _safe_div_cos(du, cos, _metric_like(grid.R * grid.dlon, du))
    else:
        du = du / dx
    return du, dv / dy


@advect_momentum.register(CartesianCGrid2D)
@advect_momentum.register(SphericalCGrid2D)
@advect_momentum.register(CartesianCGrid3D)
@advect_momentum.register(SphericalCGrid3D)
def _advect_momentum(
    grid: Any, u: Any, v: Any, *, form: str, mask: Any
) -> tuple[Any, Any]:
    """The momentum advection in vector-invariant form on a 2-D or 3-D C-grid.

    du = (ζ v) − δₓK and dv = −(ζ u) − δ_y K, with ζ at X, K = ½(ū² + v̄²) at T, and
    the products as ``form`` says. ``"arakawa_lamb"`` is handed to
    ``_advect_arakawa_lamb``.
    """
    u, v = (without_dry(x, mask, at, len(grid.axes)) for x, at in ((u, "U"), (v, "V")))
    # on a 3-D grid the mask acts on the velocities and the tendencies only
    inner = mask if len(grid.axes) == 2 else None
    if form == "arakawa_lamb":
        return _advect_arakawa_lamb(grid, u, v, mask)

    def to(f: Any, src: str, dst: str) -> Any:
        return interpolate(f, grid, src=src, dst=dst, mask=inner)

    zeta = curl(u, v, grid, mask=inner)
    # K[j, i] = ½ (u_T² + v_T²)
    kinetic = interior(0.5 * (to(u, "U", "T")[_C] ** 2 + to(v, "V", "T")[_C] ** 2), u)
    dk_dx = difference(kinetic, grid, axis="x", src="T", dst="U", mask=inner)
    dk_dy = difference(kinetic, grid, axis="y", src="T", dst="V", mask=inner)

    def energy() -> tuple[Any, Any]:
        # the product at X, averaged to U and V
        zv = interior(zeta[_C] * to(v, "V", "X")[_C], u)
        zu = interior(zeta[_C] * to(u, "U", "X")[_C], v)
        return to(zv, "X", "U"), to(zu, "X", "V")

    def enstrophy() -> tuple[Any, Any]:
        zv = interior(to(zeta, "X", "U")[_C] * to(v, "V", "U")[_C], u)
        zu = interior(to(zeta, "X", "V")[_C] * to(u, "U", "V")[_C], v)
        return zv, zu

    if form == "energy":
        zv, zu = energy()
    elif form == "enstrophy":
        zv, zu = enstrophy()
    else:
        (zv_e, zu_e), (zv_s, zu_s) = energy(), enstrophy()
        zv = interior(BLEND * zv_e[_C] + (1.0 - BLEND) * zv_s[_C], u)
        zu = interior(BLEND * zu_e[_C] + (1.0 - BLEND) * zu_s[_C], v)
    # du = +(ζ v)_U - ∂K/∂x,  dv = -(ζ u)_V - ∂K/∂y
    du = interior(zv[_CC] - dk_dx[_CC], u, ghost=2)
    dv = interior(-zu[_CC] - dk_dy[_CC], v, ghost=2)
    if mask is None:
        return du, dv
    return du * mask.wet(at="U"), dv * mask.wet(at="V")


def _advect_arakawa_lamb(grid: Any, u: Any, v: Any, mask: Any) -> tuple[Any, Any]:
    """The scheme of Arakawa and Lamb, with the kinetic energy that matches it."""
    zv, zu = vortex_force(
        curl(u, v, grid, mask=mask), u, v, grid, form="arakawa_lamb", mask=mask
    )
    kinetic = kinetic_energy(u, v, grid, mask=mask)
    dk_dx = difference(kinetic, grid, axis="x", src="T", dst="U", mask=mask)
    dk_dy = difference(kinetic, grid, axis="y", src="T", dst="V", mask=mask)
    return (
        interior(zv[_CC] - dk_dx[_CC], u, ghost=2),
        interior(zu[_CC] - dk_dy[_CC], v, ghost=2),
    )
