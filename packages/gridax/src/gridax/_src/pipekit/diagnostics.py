"""Diagnostic and reduction operators (2-D Cartesian).

Thin wrappers over the canonical diagnostics: each body is a call of one. Fields are
    ``[*batch, Ny, Nx]``;
the reductions keep the leading axes::

    x : [T, Ny, Nx]  ──DomainIntegral──►  [T]

so a conservation check over a trajectory is a three-node graph::

    E = TotalEnergy(grid=G)(
        KineticEnergy(grid=G)(u, v), AvailablePE(grid=G, g_prime=g)(h)
    )
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from gridax._src.boundary.regions import embed, interior
from gridax._src.operators.calculus import curl
from gridax._src.operators.diagnostics import (
    available_potential_energy,
    enstrophy,
    kinetic_energy,
    okubo_weiss_parameter,
    qg_potential_vorticity,
    shear_strain,
    strain_rate_squared,
    sw_potential_vorticity,
    tensor_strain,
)
from gridax._src.operators.reductions import area_mean, area_sum
from gridax._src.pipekit.base import GridOperator, over_leading


Field = Float[Array, "*batch Ny Nx"]
Scalar = Float[Array, "*batch"]


class RelativeVorticity(GridOperator):
    """ζ = δₓv / Δx − δ_y u / Δy at X-points.  ``(U, V) → X``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import RelativeVorticity
        >>> G = (4, 4, 1.0, 1.0)
        >>> v = np.tile(np.arange(6.0), (6, 1))  # v rises by 1 per cell
        >>> zeta = RelativeVorticity(grid=G)(np.zeros((6, 6)), v)
        >>> bool(np.allclose(zeta[1:-1, 1:-1], 1.0 / 0.25))
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return curl(u, v, self.grid)


class PotentialVorticity(GridOperator):
    """Shallow-water PV q = (ζ + f) / h at X-points.  ``(U, V, T, T) → X``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import PotentialVorticity
        >>> G = (4, 4, 1.0, 1.0)
        >>> z, one = np.zeros((6, 6)), np.ones((6, 6))
        >>> q = PotentialVorticity(grid=G)(z, z, 2.0 * one, one)
        >>> bool(np.allclose(q[1:-1, 1:-1], 0.5))
        True
    """

    def _apply(self, u: Field, v: Field, h: Field, f: Field) -> Field:
        return sw_potential_vorticity(u, v, h, f, self.grid)


class Enstrophy(GridOperator):
    """½ ζ² at X-points.  ``(U, V) → X``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Enstrophy
        >>> G = (4, 4, 1.0, 1.0)
        >>> v = np.tile(np.arange(6.0), (6, 1))  # ζ = 4 everywhere
        >>> e = Enstrophy(grid=G)(np.zeros((6, 6)), v)
        >>> bool(np.allclose(e[1:-1, 1:-1], 0.5 * 4.0**2))
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return enstrophy(curl(u, v, self.grid))


class QGPotentialVorticity(GridOperator):
    """Single-layer QG PV q = (∇²ψ + β (y − y₀)) / f₀ at T-points.  ``T → T``.

    y = j Δy at the T-points (ghost ring included).

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        f0: Reference Coriolis parameter (learnable).
        beta: Meridional gradient ∂f/∂y (learnable).
        y0: Reference y; ``None`` is the domain centre, ``(Ny − 1) Δy / 2``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import QGPotentialVorticity
        >>> G = (4, 4, 1.0, 1.0)
        >>> op = QGPotentialVorticity(grid=G, f0=2.0, beta=1.0)
        >>> q = op(np.zeros((6, 6), np.float32))  # psi = 0: q = beta (y - y0) / f0
        >>> q[1:-1, 2].tolist()
        [-0.1875, -0.0625, 0.0625, 0.1875]
    """

    f0: jax.Array = eqx.field(converter=jnp.asarray, kw_only=True)
    beta: jax.Array = eqx.field(converter=jnp.asarray, default=0.0, kw_only=True)
    y0: float | None = eqx.field(static=True, default=None, kw_only=True)

    def _apply(self, psi: Field) -> Field:
        g = self.grid
        # T[j] sits at y = j Δy
        y = jnp.asarray(g.coords("y"), dtype=psi.dtype)
        Y = jnp.broadcast_to(y[:, None], (g.Ny, g.Nx))
        y0 = (y[0] + y[-1]) / 2 if self.y0 is None else self.y0
        return qg_potential_vorticity(psi, g, f0=self.f0, beta=self.beta, y=Y, y0=y0)


class KineticEnergy(GridOperator):
    """½ (ū² + v̄²) at T-points (velocities averaged to T).  ``(U, V) → T``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import KineticEnergy
        >>> G = (4, 4, 1.0, 1.0)
        >>> ke = KineticEnergy(grid=G)(3.0 * np.ones((6, 6)), 4.0 * np.ones((6, 6)))
        >>> bool(np.allclose(ke[1:-1, 1:-1], 0.5 * (3.0**2 + 4.0**2)))
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return kinetic_energy(u, v, self.grid)


class AvailablePE(GridOperator):
    """½ g′ (h − H)² at T-points.  ``T → T``.

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        g_prime: Reduced gravity (learnable).
        H: Reference thickness (learnable), broadcast over the grid.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import AvailablePE
        >>> G = (4, 4, 1.0, 1.0)
        >>> ape = AvailablePE(grid=G, g_prime=1.0)(2.0 * np.ones((6, 6)))
        >>> bool(np.allclose(ape[1:-1, 1:-1], 0.5 * 1.0 * 2.0**2))
        True
    """

    g_prime: jax.Array = eqx.field(converter=jnp.asarray, kw_only=True)
    H: jax.Array = eqx.field(converter=jnp.asarray, default=0.0, kw_only=True)

    def _apply(self, h: Field) -> Field:
        H = jnp.broadcast_to(self.H, h.shape)
        h, H = interior(h, self.grid), interior(H, self.grid)
        return embed(available_potential_energy(h, H, self.g_prime), self.grid)


#: ``component -> canonical function`` of `Strain`.
STRAIN_COMPONENTS = {
    "shear": shear_strain,
    "tensor": tensor_strain,
    "magnitude_squared": strain_rate_squared,
}


class Strain(GridOperator):
    """A strain component: shear σ_s (X), tensor σₙ (T) or σ_s² + σₙ² (T).

    Attributes:
        grid: The grid, or ``(nx_interior, ny_interior, Lx, Ly)``.
        component: Which component: ``"shear"``, ``"tensor"`` or
            ``"magnitude_squared"``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import Strain
        >>> G = (4, 4, 1.0, 1.0)
        >>> v = np.tile(np.arange(6.0), (6, 1))  # v rises by 1 per cell
        >>> shear = Strain(grid=G, component="shear")(np.zeros((6, 6)), v)
        >>> bool(np.allclose(shear[1:-1, 1:-1], 4.0))
        True
        >>> Strain(
        ...     grid=G, component="vorticity"
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: component
    """

    component: str = eqx.field(static=True, kw_only=True)

    def __check_init__(self) -> None:
        if self.component not in STRAIN_COMPONENTS:
            raise ValueError(
                f"component {self.component!r} is not available; "
                f"valid: {sorted(STRAIN_COMPONENTS)}"
            )

    def _apply(self, u: Field, v: Field) -> Field:
        return STRAIN_COMPONENTS[self.component](u, v, self.grid)


class OkuboWeiss(GridOperator):
    """W = σₙ² + σ_s² − ζ² at T-points (W < 0: vortex cores).  ``(U, V) → T``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import OkuboWeiss
        >>> G = (4, 4, 1.0, 1.0)
        >>> w = OkuboWeiss(grid=G)(3.0 * np.ones((6, 6)), 4.0 * np.ones((6, 6)))
        >>> bool(np.allclose(w[1:-1, 1:-1], 0.0))  # uniform flow has no strain
        True
    """

    def _apply(self, u: Field, v: Field) -> Field:
        return okubo_weiss_parameter(u, v, self.grid)


class _Reduction(GridOperator):
    """A number per leading index, from the whole domain."""

    @property
    def halo(self) -> int:
        raise AttributeError(
            f"{type(self).__name__} reads the whole domain and has no halo"
        )


class TotalEnergy(_Reduction):
    """E = ∑_interior (KE + APE) ΔA (`area_sum`), one value per leading index.

    ``(T, T) → [*batch]``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import TotalEnergy
        >>> G = (4, 4, 1.0, 1.0)
        >>> ke = np.ones((3, 6, 6))  # three members, unit energy per cell
        >>> TotalEnergy(grid=G)(
        ...     ke, np.zeros((3, 6, 6))
        ... ).tolist()  # 16 cells of ΔA = 1/16
        [1.0, 1.0, 1.0]
    """

    def _apply(self, ke: Field, ape: Field) -> Scalar:
        return over_leading(lambda f: area_sum(f, self.grid))(ke + ape)


class DomainIntegral(_Reduction):
    """∑_interior x ΔA over the T-cells (`area_sum`).  ``T → [*batch]``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import DomainIntegral
        >>> G = (4, 4, 1.0, 1.0)
        >>> DomainIntegral(grid=G)(np.ones((2, 6, 6))).tolist()
        [1.0, 1.0]
    """

    def _apply(self, x: Field) -> Scalar:
        return over_leading(lambda f: area_sum(f, self.grid))(x)


class DomainMean(_Reduction):
    """Area-weighted interior mean ⟨x⟩ (`area_mean`).  ``T → [*batch]``.

    Examples:
        >>> import numpy as np
        >>> from gridax.pipekit import DomainMean
        >>> G = (4, 4, 1.0, 1.0)
        >>> float(DomainMean(grid=G)(2.0 * np.ones((6, 6))))
        2.0
    """

    def _apply(self, x: Field) -> Scalar:
        return over_leading(lambda f: area_mean(f, self.grid))(x)
