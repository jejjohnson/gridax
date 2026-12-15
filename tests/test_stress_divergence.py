"""`stress_divergence` and `biharmonic_stress_divergence` (#585).

The divergence of the stress ``2νE`` moves momentum and makes none, drains
kinetic energy at exactly the rate ``∑ ν D_T² + ∑ ν̄ D_S²`` (summation by parts,
so to rounding), vanishes on a rigid rotation and a uniform flow, and with a
constant ``ν`` is the Laplacian of each component.
"""

from __future__ import annotations

from typing import ClassVar

import gridax as g
import jax
import jax.numpy as jnp
import numpy as np
import pytest


GRID = g.CartesianCGrid2D.from_interior(16, 12, 3.0, 2.0)
PERIODIC = g.BC(x=g.Periodic(), y=g.Periodic())
INNER = (slice(1, -1), slice(1, -1))
SEEDS = [0, 1, 2]


def _random(seed: int, grid=GRID):
    """A random velocity and a random viscosity ν ≥ 0, with no ghost ring filled."""
    rng = np.random.default_rng(seed)
    u, v = rng.normal(size=grid.shape), rng.normal(size=grid.shape)
    return u, v, rng.random(grid.shape)


def _periodic(seed: int):
    """A random state with a periodic ghost ring."""
    u, v, nu = _random(seed)
    return (
        g.fill_ghosts(u, GRID, PERIODIC, stagger="U"),
        g.fill_ghosts(v, GRID, PERIODIC, stagger="V"),
        g.fill_ghosts(nu, GRID, PERIODIC),
    )


def _coords(at: str):
    """The x and y coordinates of the points ``at``, as full arrays."""
    x = np.broadcast_to(GRID.coords("x", at=at)[None, :], GRID.shape)
    y = np.broadcast_to(GRID.coords("y", at=at)[:, None], GRID.shape)
    return x, y


def _closed(u, v):
    """``u`` and ``v`` with no flow through the four walls."""
    u, v = np.array(u), np.array(v)
    u[:, 0], u[:, -2] = 0.0, 0.0
    v[0, :], v[-2, :] = 0.0, 0.0
    return u, v


def _nu_bar(nu):
    """ν at X, the mean of the four cells around each corner."""
    out = np.zeros(nu.shape)
    out[:-1, :-1] = 0.25 * (nu[:-1, :-1] + nu[1:, :-1] + nu[:-1, 1:] + nu[1:, 1:])
    return out


def _dissipation(u, v, nu, at_t, at_x, mask=None):
    """``−∑_T ν D_T² − ∑_X ν̄ D_S²``, from gridax's own strain rates."""
    tension = np.asarray(g.tensor_strain(u, v, GRID, mask=mask))
    shear = np.asarray(g.shear_strain(u, v, GRID, mask=mask))
    return -(nu * tension**2)[at_t].sum() - (_nu_bar(nu) * shear**2)[at_x].sum()


def _work(u, v, du, dv):
    """``∑_U u ∂ₜu + ∑_V v ∂ₜv`` over the interior faces."""
    return float((u * du)[INNER].sum() + (v * dv)[INNER].sum())


def _closed_points():
    """The interior cells and the corners strictly inside the walls."""
    at_t = np.zeros(GRID.shape, dtype=bool)
    at_t[1:-1, 1:-1] = True
    at_x = np.zeros(GRID.shape, dtype=bool)
    at_x[1:-2, 1:-2] = True
    return at_t, at_x


class TestPeriodic:
    @pytest.mark.parametrize("seed", SEEDS)
    def test_momentum_is_conserved(self, seed):
        u, v, nu = _periodic(seed)
        du, dv = g.stress_divergence(u, v, nu, GRID, wall="open")
        for d in (np.asarray(du)[INNER], np.asarray(dv)[INNER]):
            assert abs(d.sum()) < 1e-13 * np.abs(d).sum()

    @pytest.mark.parametrize("seed", SEEDS)
    def test_energy_identity(self, seed):
        u, v, nu = _periodic(seed)
        du, dv = g.stress_divergence(u, v, nu, GRID, wall="open")
        inner = np.zeros(GRID.shape, dtype=bool)
        inner[INNER] = True
        want = _dissipation(u, v, np.asarray(nu), inner, inner)
        assert want < 0.0
        np.testing.assert_allclose(_work(u, v, du, dv), want, rtol=1e-13)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_constant_viscosity_is_the_laplacian(self, seed):
        """Any flow, not only a divergence-free one: the stress has no trace."""
        u, v, _ = _periodic(seed)
        du, dv = g.stress_divergence(u, v, 0.7, GRID, wall="open")
        for got, f in ((du, u), (dv, v)):
            want = g.diffuse(f, GRID, kappa=0.7, wall="open")
            np.testing.assert_allclose(got, want, atol=1e-13 * np.abs(want).max())


class TestZeroStrain:
    @pytest.mark.parametrize(
        ("a", "b", "c", "d"),
        [(0.0, -1.3, 1.3, 0.0), (0.4, 0.0, 0.0, -0.7)],
        ids=["rigid_rotation", "uniform_flow"],
    )
    def test_no_tendency(self, a, b, c, d):
        """``u = a + b y``, ``v = d + c x``: a rotation for ``c = −b``, else uniform."""
        _, y_u = _coords("U")
        x_v, _ = _coords("V")
        u, v = a + b * y_u, d + c * x_v
        nu = 1.0 + np.random.default_rng(3).random(GRID.shape)
        du, dv = g.stress_divergence(u, v, nu, GRID, wall="open")
        assert float(jnp.abs(du).max()) < 1e-13
        assert float(jnp.abs(dv).max()) < 1e-13


class TestClosedWalls:
    @pytest.mark.parametrize("seed", SEEDS)
    def test_energy_identity(self, seed):
        u, v, nu = _random(seed)
        u, v = _closed(u, v)
        du, dv = g.stress_divergence(u, v, nu, GRID)
        want = _dissipation(u, v, nu, *_closed_points())
        np.testing.assert_allclose(_work(u, v, du, dv), want, rtol=1e-13)

    def test_zero_on_the_walls_and_the_ghost_ring(self):
        u, v, nu = _random(4)
        du, dv = g.stress_divergence(u, v, nu, GRID)
        du, dv = np.asarray(du), np.asarray(dv)
        assert not du[:, [0, -2, -1]].any() and not du[[0, -1], :].any()
        assert not dv[[0, -2, -1], :].any() and not dv[:, [0, -1]].any()

    def test_no_ghost_cell_and_no_wall_velocity_is_read(self):
        u, v, nu = _random(5)
        cu, cv = _closed(u, v)
        want = g.stress_divergence(cu, cv, nu, GRID)
        noisy = [np.array(f) for f in (u, v, nu)]
        for f in noisy:
            f[[0, -1], :], f[:, [0, -1]] = np.nan, np.nan
        got = g.stress_divergence(*noisy, GRID)
        for a, b in zip(got, want, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_divergence_free_flow_matches_the_laplacian_inside(self):
        """A constant ν on ``u = −δ_y ψ``, ``v = δₓψ`` is ``ν∇²`` away from the walls."""
        x, y = _coords("X")
        # zero on the walls, the corners X[0, :], X[-2, :], X[:, 0] and X[:, -2]
        x, y = x - x[0, 0], y - y[0, 0]
        psi = np.sin(np.pi * x / 3.0) * np.sin(np.pi * y / 2.0)
        dx, dy = GRID.spacing("x"), GRID.spacing("y")
        u, v = np.zeros(GRID.shape), np.zeros(GRID.shape)
        # u[j, i+½] = -(ψ[j+½, i+½] - ψ[j-½, i+½]) / Δy
        u[1:, :] = -(psi[1:, :] - psi[:-1, :]) / dy
        # v[j+½, i] = (ψ[j+½, i+½] - ψ[j+½, i-½]) / Δx
        v[:, 1:] = (psi[:, 1:] - psi[:, :-1]) / dx
        u, v = _closed(u, v)
        assert float(np.abs(g.divergence(u, v, GRID)).max()) < 1e-12
        du, dv = g.stress_divergence(u, v, 0.3, GRID)
        lu = g.diffuse(u, GRID, kappa=0.3, wall="open")
        lv = g.diffuse(v, GRID, kappa=0.3, wall="open")
        np.testing.assert_allclose(du[2:-2, 2:-3], lu[2:-2, 2:-3], atol=1e-12)
        np.testing.assert_allclose(dv[2:-3, 2:-2], lv[2:-3, 2:-2], atol=1e-12)


class TestMask:
    @staticmethod
    def _mask():
        wet = np.ones(GRID.shape, dtype=bool)
        wet[5:8, 6:9] = False
        wet[1:3, 1:3] = False
        return g.Mask2D.from_grid(GRID, wet)

    @pytest.mark.parametrize("seed", SEEDS)
    def test_energy_identity_around_an_island(self, seed):
        mask = self._mask()
        u, v, nu = _random(seed)
        u, v = _closed(u, v)
        u = np.where(mask.wet(at="U"), u, 0.0)
        v = np.where(mask.wet(at="V"), v, 0.0)
        du, dv = g.stress_divergence(u, v, nu, GRID, mask=mask)
        at_t, at_x = _closed_points()
        at_t &= mask.wet()
        at_x &= mask.wet(at="X", kind="strict")
        want = _dissipation(u, v, nu, at_t, at_x, mask=mask)
        np.testing.assert_allclose(_work(u, v, du, dv), want, rtol=1e-13)

    def test_dry_faces_are_zero(self):
        mask = self._mask()
        du, dv = g.stress_divergence(*_random(6), GRID, mask=mask)
        assert not np.asarray(du)[~mask.wet(at="U")].any()
        assert not np.asarray(dv)[~mask.wet(at="V")].any()

    def test_all_ocean_is_no_mask(self):
        mask = g.Mask2D.from_grid(GRID, np.ones(GRID.shape, dtype=bool))
        fields = _random(7)
        for op in (g.stress_divergence, g.biharmonic_stress_divergence):
            got = op(*fields, GRID, mask=mask)
            want = op(*fields, GRID)
            for a, b in zip(got, want, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_open_with_a_mask_raises(self):
        with pytest.raises(NotImplementedError, match="mask"):
            g.stress_divergence(*_random(8), GRID, mask=self._mask(), wall="open")


class TestBiharmonic:
    def test_constant_viscosity_matches_biharmonic_inside(self):
        """``−S(ν₄; S(1; u, v))`` with a constant ν₄ is ``−ν₄∇⁴`` away from the walls."""
        u, v, _ = _random(9, g.CartesianCGrid2D.from_interior(24, 24, 1.0, 1.0))
        grid = g.CartesianCGrid2D.from_interior(24, 24, 1.0, 1.0)
        du, dv = g.biharmonic_stress_divergence(u, v, 0.2, grid)
        for got, f in ((du, u), (dv, v)):
            want = g.biharmonic(f, grid, kappa4=0.2)
            inner = (slice(5, -5), slice(5, -5))
            np.testing.assert_allclose(
                got[inner], want[inner], atol=1e-12 * np.abs(want).max()
            )

    @pytest.mark.parametrize("seed", SEEDS)
    def test_constant_viscosity_drains_energy(self, seed):
        u, v, _ = _random(seed)
        u, v = _closed(u, v)
        du, dv = g.biharmonic_stress_divergence(u, v, 0.5, GRID)
        assert _work(u, v, du, dv) < 0.0


class TestTransforms:
    def test_jit_matches_eager(self):
        u, v, nu = (jnp.asarray(f) for f in _random(10))
        for op in (g.stress_divergence, g.biharmonic_stress_divergence):
            want = op(u, v, nu, GRID)
            got = jax.jit(lambda a, b, c, op=op: op(a, b, c, GRID))(u, v, nu)
            for a, b in zip(got, want, strict=True):
                # XLA may reassociate the sums: rounding, relative to the largest value
                np.testing.assert_allclose(a, b, atol=1e-13 * np.abs(b).max())

    def test_vmap_matches_a_loop(self):
        members = [_random(s) for s in (11, 12, 13)]
        u, v, nu = (jnp.stack([jnp.asarray(m[k]) for m in members]) for k in range(3))
        got = jax.vmap(lambda a, b, c: g.stress_divergence(a, b, c, GRID))(u, v, nu)
        for k, m in enumerate(members):
            want = g.stress_divergence(*m, GRID)
            for a, b in zip(got, want, strict=True):
                np.testing.assert_allclose(a[k], b, rtol=1e-14, atol=1e-14)

    def test_gradient_with_respect_to_the_viscosity(self):
        """``∂/∂ν[j, i]`` of the work is ``−D_T² − ¼ ∑ D_S²`` over the four corners."""
        u, v, nu = _random(14)
        u, v = _closed(u, v)

        def work(nu):
            du, dv = g.stress_divergence(u, v, nu, GRID)
            return jnp.sum(u * du) + jnp.sum(v * dv)

        got = np.asarray(jax.grad(work)(jnp.asarray(nu)))
        at_t, at_x = _closed_points()
        tension = np.asarray(g.tensor_strain(u, v, GRID))
        shear2 = np.where(at_x, np.asarray(g.shear_strain(u, v, GRID)) ** 2, 0.0)
        corners = np.zeros(GRID.shape)
        # the corners of cell (j, i): (j±½, i±½)
        corners[1:, 1:] = 0.25 * (
            shear2[1:, 1:] + shear2[:-1, 1:] + shear2[1:, :-1] + shear2[:-1, :-1]
        )
        want = np.where(at_t, -(tension**2) - corners, 0.0)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


class TestBroadcasting:
    """Operands whose leading axes broadcast give the broadcast tendencies."""

    # (u, v, nu) leading shapes; () is an unbatched [Ny, Nx] field
    SHAPES: ClassVar = [
        ((), (2,), ()),
        ((2,), (), (1,)),
        ((1,), (3,), (3,)),
        ((), (), (2,)),
    ]

    @staticmethod
    def _operands(lead_u, lead_v, lead_nu):
        """Random u, v and ν with the given leading shapes."""
        rng = np.random.default_rng(15)
        return (
            rng.normal(size=(*lead_u, *GRID.shape)),
            rng.normal(size=(*lead_v, *GRID.shape)),
            rng.random(size=(*lead_nu, *GRID.shape)),
        )

    @pytest.mark.parametrize(
        "op", [g.stress_divergence, g.biharmonic_stress_divergence]
    )
    @pytest.mark.parametrize("leads", SHAPES)
    def test_arrays_equal_the_broadcast_operands(self, op, leads):
        u, v, nu = self._operands(*leads)
        shape = np.broadcast_shapes(u.shape, v.shape, nu.shape)
        want = op(*(np.broadcast_to(f, shape) for f in (u, v, nu)), GRID)
        got = op(u, v, nu, GRID)
        for a, b in zip(got, want, strict=True):
            assert np.shape(a) == shape
            np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize(
        "op", [g.stress_divergence, g.biharmonic_stress_divergence]
    )
    def test_fields_on_different_dims(self, op):
        """A U field on (y, x) and a V field on (level, y, x) give (level, y, x)."""
        u, v, nu = self._operands((), (2,), ())
        du, dv = op(
            g.CField(u, ("y", "x"), loc="U"),
            g.CField(v, ("level", "y", "x"), loc="V"),
            g.CField(nu, ("y", "x"), loc="T"),
            GRID,
        )
        want = op(np.broadcast_to(u, v.shape), v, nu, GRID)
        for got, b in zip((du, dv), want, strict=True):
            assert got.dims == ("level", "y", "x")
            np.testing.assert_array_equal(got.data, b)
