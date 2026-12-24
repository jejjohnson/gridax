"""Tests for diagnostic operators: strain, enstrophy, energy, Okubo-Weiss, QG PV, vertical velocity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import CartesianCGrid2D, CartesianCGrid3D, Mask2D, Mask3D, area_sum
from gridax._src.operators.diagnostics import (
    available_potential_energy,
    enstrophy,
    kinetic_energy,
    okubo_weiss,
    potential_enstrophy,
    potential_vorticity,
    shear_strain,
    smagorinsky_diffusivity,
    strain_magnitude_squared,
    strain_rate_squared,
    stretching_term,
    tensor_strain,
)
from gridax._src.operators.jacobian import arakawa_jacobian

from tests.fixtures.bindings import (
    Difference2D,
    bernoulli_potential,
    qg_potential_vorticity,
    vertical_velocity,
)


@pytest.fixture
def grid2d():
    return CartesianCGrid2D.from_interior(8, 8, 1.0, 1.0)


@pytest.fixture
def grid3d():
    return CartesianCGrid3D.from_interior(6, 6, 4, 1.0, 1.0, 1.0)


# ======================================================================
# Kinetic energy (existing)
# ======================================================================


class TestKineticEnergy:
    def test_output_shape(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        assert kinetic_energy(u, v, grid2d).shape == (grid2d.Ny, grid2d.Nx)

    def test_zero_velocity(self, grid2d):
        u = jnp.zeros((grid2d.Ny, grid2d.Nx))
        v = jnp.zeros((grid2d.Ny, grid2d.Nx))
        result = kinetic_energy(u, v, grid2d)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_ghost_ring_zero(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = kinetic_energy(u, v, grid2d)
        np.testing.assert_allclose(result[0, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[-1, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[:, 0], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[:, -1], 0.0, atol=1e-10)

    def test_uniform_velocity(self, grid2d):
        c = 3.0
        u = c * jnp.ones((grid2d.Ny, grid2d.Nx))
        v = c * jnp.ones((grid2d.Ny, grid2d.Nx))
        result = kinetic_energy(u, v, grid2d)
        # KE = 0.5 * (u^2 + v^2) = 0.5 * (9 + 9) = 9
        np.testing.assert_allclose(result[1:-1, 1:-1], c**2, rtol=1e-5)


# ======================================================================
# Bernoulli potential (existing)
# ======================================================================


class TestBernoulliPotential:
    def test_output_shape(self, grid2d):
        h = jnp.ones((grid2d.Ny, grid2d.Nx))
        u = jnp.zeros((grid2d.Ny, grid2d.Nx))
        v = jnp.zeros((grid2d.Ny, grid2d.Nx))
        assert bernoulli_potential(h, u, v).shape == (grid2d.Ny, grid2d.Nx)

    def test_zero_velocity(self, grid2d):
        h = 2.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        u = jnp.zeros((grid2d.Ny, grid2d.Nx))
        v = jnp.zeros((grid2d.Ny, grid2d.Nx))
        g = 10.0
        result = bernoulli_potential(h, u, v, gravity=g)
        np.testing.assert_allclose(result[1:-1, 1:-1], g * 2.0, rtol=1e-5)


# ======================================================================
# Strain operators (Issue #2)
# ======================================================================


class TestShearStrain:
    def test_output_shape(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = shear_strain(u, v, grid2d)
        assert result.shape == (grid2d.Ny, grid2d.Nx)

    def test_uniform_field_zero(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = shear_strain(u, v, grid2d)
        np.testing.assert_allclose(result[1:-1, 1:-1], 0.0, atol=1e-10)

    def test_linear_fields(self, grid2d):
        """u = a*y, v = b*x => Ss = b + a at X-points."""
        a, b = 2.0, 3.0
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        u = jnp.broadcast_to(a * y[:, None], (grid2d.Ny, grid2d.Nx))
        v = jnp.broadcast_to(b * x, (grid2d.Ny, grid2d.Nx))
        result = shear_strain(u, v, grid2d)
        np.testing.assert_allclose(result[1:-1, 1:-1], a + b, rtol=1e-5)

    def test_ghost_ring_zero(self, grid2d):
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        u = jnp.broadcast_to(y[:, None], (grid2d.Ny, grid2d.Nx))
        v = jnp.broadcast_to(x, (grid2d.Ny, grid2d.Nx))
        result = shear_strain(u, v, grid2d)
        np.testing.assert_allclose(result[0, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[-1, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[:, 0], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[:, -1], 0.0, atol=1e-10)


class TestTensorStrain:
    def test_output_shape(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = tensor_strain(u, v, grid2d)
        assert result.shape == (grid2d.Ny, grid2d.Nx)

    def test_uniform_field_zero(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = tensor_strain(u, v, grid2d)
        np.testing.assert_allclose(result[1:-1, 1:-1], 0.0, atol=1e-10)

    def test_linear_fields(self, grid2d):
        """u = a*x, v = b*y => Sn = a - b at T-points."""
        a, b = 5.0, 2.0
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        u = jnp.broadcast_to(a * x, (grid2d.Ny, grid2d.Nx))
        v = jnp.broadcast_to(b * y[:, None], (grid2d.Ny, grid2d.Nx))
        result = tensor_strain(u, v, grid2d)
        np.testing.assert_allclose(result[1:-1, 1:-1], a - b, rtol=1e-5)


class TestStrainMagnitudeSquared:
    def test_zero_strain(self):
        sn = jnp.zeros((10, 10))
        ss = jnp.zeros((10, 10))
        result = strain_magnitude_squared(sn, ss)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_known_values(self):
        sn = 3.0 * jnp.ones((10, 10))
        ss = 4.0 * jnp.ones((10, 10))
        result = strain_magnitude_squared(sn, ss)
        np.testing.assert_allclose(result, 25.0, rtol=1e-5)


class TestOkuboWeiss:
    def test_strain_dominated(self):
        sn = 3.0 * jnp.ones((10, 10))
        ss = 4.0 * jnp.ones((10, 10))
        omega = 1.0 * jnp.ones((10, 10))
        result = okubo_weiss(sn, ss, omega)
        # OW = 9 + 16 - 1 = 24 > 0 (strain dominated)
        np.testing.assert_allclose(result, 24.0, rtol=1e-5)

    def test_vorticity_dominated(self):
        sn = 1.0 * jnp.ones((10, 10))
        ss = 1.0 * jnp.ones((10, 10))
        omega = 5.0 * jnp.ones((10, 10))
        result = okubo_weiss(sn, ss, omega)
        # OW = 1 + 1 - 25 = -23 < 0 (vorticity dominated)
        np.testing.assert_allclose(result, -23.0, rtol=1e-5)

    def test_zero_all(self):
        z = jnp.zeros((10, 10))
        result = okubo_weiss(z, z, z)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)


# ======================================================================
# Enstrophy (Issues #2, #73)
# ======================================================================


class TestEnstrophy:
    def test_zero_vorticity(self):
        omega = jnp.zeros((10, 10))
        result = enstrophy(omega)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_known_value(self):
        omega = 4.0 * jnp.ones((10, 10))
        result = enstrophy(omega)
        # 0.5 * 16 = 8
        np.testing.assert_allclose(result, 8.0, rtol=1e-5)

    def test_negative_vorticity(self):
        omega = -3.0 * jnp.ones((10, 10))
        result = enstrophy(omega)
        np.testing.assert_allclose(result, 4.5, rtol=1e-5)


class TestPotentialEnstrophy:
    def test_known_value(self):
        q = 2.0 * jnp.ones((10, 10))
        h = 3.0 * jnp.ones((10, 10))
        result = potential_enstrophy(q, h)
        # 0.5 * 4 * 3 = 6
        np.testing.assert_allclose(result, 6.0, rtol=1e-5)

    def test_zero_q(self):
        q = jnp.zeros((10, 10))
        h = jnp.ones((10, 10))
        result = potential_enstrophy(q, h)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)


# ======================================================================
# Available potential energy (Issue #73)
# ======================================================================


class TestAvailablePotentialEnergy:
    def test_zero_perturbation(self):
        h = 5.0 * jnp.ones((10, 10))
        H = 5.0 * jnp.ones((10, 10))
        result = available_potential_energy(h, H, g_prime=1.0)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_known_value(self):
        h = 6.0 * jnp.ones((10, 10))
        H = 4.0 * jnp.ones((10, 10))
        g_prime = 2.0
        result = available_potential_energy(h, H, g_prime)
        # 0.5 * 2 * (6-4)^2 = 0.5 * 2 * 4 = 4
        np.testing.assert_allclose(result, 4.0, rtol=1e-5)


# ======================================================================
# QG potential vorticity (Issue #73)
# ======================================================================


class TestQGPotentialVorticity:
    def test_output_shape(self, grid2d):
        psi = jnp.zeros((grid2d.Ny, grid2d.Nx))
        y = jnp.broadcast_to(
            jnp.arange(grid2d.Ny, dtype=float)[:, None] * grid2d.spacing("y"),
            (grid2d.Ny, grid2d.Nx),
        )
        result = qg_potential_vorticity(
            psi,
            f0=1e-4,
            beta=1e-11,
            dx=grid2d.spacing("x"),
            dy=grid2d.spacing("y"),
            y=y,
            y0=0.0,
        )
        assert result.shape == (grid2d.Ny, grid2d.Nx)

    def test_ghost_ring_zero(self, grid2d):
        psi = jnp.ones((grid2d.Ny, grid2d.Nx))
        y = jnp.broadcast_to(
            jnp.arange(grid2d.Ny, dtype=float)[:, None] * grid2d.spacing("y"),
            (grid2d.Ny, grid2d.Nx),
        )
        result = qg_potential_vorticity(
            psi,
            f0=1e-4,
            beta=0.0,
            dx=grid2d.spacing("x"),
            dy=grid2d.spacing("y"),
            y=y,
            y0=0.0,
        )
        np.testing.assert_allclose(result[0, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[-1, :], 0.0, atol=1e-10)

    def test_beta_plane_only(self, grid2d):
        """Zero psi => q = beta*(y - y0)/f0."""
        psi = jnp.zeros((grid2d.Ny, grid2d.Nx))
        f0, beta, y0 = 1e-4, 2e-11, 0.5
        y = jnp.broadcast_to(
            jnp.arange(grid2d.Ny, dtype=float)[:, None] * grid2d.spacing("y"),
            (grid2d.Ny, grid2d.Nx),
        )
        result = qg_potential_vorticity(
            psi,
            f0=f0,
            beta=beta,
            dx=grid2d.spacing("x"),
            dy=grid2d.spacing("y"),
            y=y,
            y0=y0,
        )
        expected = beta * (y[1:-1, 1:-1] - y0) / f0
        np.testing.assert_allclose(result[1:-1, 1:-1], expected, rtol=1e-5)

    def test_quadratic_psi(self, grid2d):
        """psi = 0.5*c*(x^2 + y^2) => laplacian = 2*c, q = 2*c/f0 + beta*(y-y0)/f0."""
        c = 1.0
        f0, beta, y0 = 1.0, 0.0, 0.0
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y_arr = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        X, Y = jnp.meshgrid(x, y_arr)
        psi = 0.5 * c * (X**2 + Y**2)
        result = qg_potential_vorticity(
            psi,
            f0=f0,
            beta=beta,
            dx=grid2d.spacing("x"),
            dy=grid2d.spacing("y"),
            y=Y,
            y0=y0,
        )
        np.testing.assert_allclose(result[1:-1, 1:-1], 2.0 * c / f0, rtol=1e-5)

    def test_multilayer_output_shape(self, grid2d):
        """Multi-layer psi [nl, Ny, Nx] via jax.vmap() returns [nl, Ny, Nx]."""
        nl = 3
        psi = jnp.zeros((nl, grid2d.Ny, grid2d.Nx))
        y = jnp.broadcast_to(
            jnp.arange(grid2d.Ny, dtype=float)[:, None] * grid2d.spacing("y"),
            (grid2d.Ny, grid2d.Nx),
        )
        qg_pv = jax.vmap(
            lambda p: qg_potential_vorticity(
                p,
                f0=1e-4,
                beta=1e-11,
                dx=grid2d.spacing("x"),
                dy=grid2d.spacing("y"),
                y=y,
                y0=0.0,
            )
        )
        A = jnp.eye(nl) * 0.01
        result = qg_pv(psi) - stretching_term(A, psi)
        assert result.shape == (nl, grid2d.Ny, grid2d.Nx)

    def test_multilayer_stretching_term(self, grid2d):
        """With zero beta and uniform psi, q = -A.psi interior values."""
        nl = 2
        f0 = 1.0
        # Uniform psi = c across both layers
        c = 5.0
        psi = c * jnp.ones((nl, grid2d.Ny, grid2d.Nx))
        y = jnp.zeros((grid2d.Ny, grid2d.Nx))
        # A is diagonal: A @ psi gives a * psi per layer
        a_val = 0.1
        A = a_val * jnp.eye(nl)
        qg_pv = jax.vmap(
            lambda p: qg_potential_vorticity(
                p,
                f0=f0,
                beta=0.0,
                dx=grid2d.spacing("x"),
                dy=grid2d.spacing("y"),
                y=y,
                y0=0.0,
            )
        )
        result = qg_pv(psi) - stretching_term(A, psi)
        # Laplacian of constant = 0, beta term = 0, so q = 0 - a_val*c
        expected = -a_val * c
        np.testing.assert_allclose(result[:, 1:-1, 1:-1], expected, rtol=1e-5)

    def test_multilayer_ghost_ring_zero(self, grid2d):
        """Ghost ring must be zero for all layers."""
        nl = 2
        psi = jnp.ones((nl, grid2d.Ny, grid2d.Nx))
        y = jnp.zeros((grid2d.Ny, grid2d.Nx))
        A = 0.01 * jnp.eye(nl)
        qg_pv = jax.vmap(
            lambda p: qg_potential_vorticity(
                p,
                f0=1.0,
                beta=0.0,
                dx=grid2d.spacing("x"),
                dy=grid2d.spacing("y"),
                y=y,
                y0=0.0,
            )
        )
        result = qg_pv(psi) - stretching_term(A, psi)
        for layer in range(nl):
            np.testing.assert_allclose(result[layer, 0, :], 0.0, atol=1e-10)
            np.testing.assert_allclose(result[layer, -1, :], 0.0, atol=1e-10)
            np.testing.assert_allclose(result[layer, :, 0], 0.0, atol=1e-10)
            np.testing.assert_allclose(result[layer, :, -1], 0.0, atol=1e-10)

    def test_multilayer_laplacian_per_layer(self, grid2d):
        """Each layer gets its own Laplacian via jax.vmap(); no stretching."""
        f0, beta, y0 = 1.0, 0.0, 0.0
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y_arr = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        X, Y = jnp.meshgrid(x, y_arr)
        # Layer 0: psi = x^2 => lap = 2; Layer 1: psi = y^2 => lap = 2
        psi_0 = 0.5 * X**2
        psi_1 = 0.5 * Y**2
        psi = jnp.stack([psi_0, psi_1], axis=0)
        qg_pv = jax.vmap(
            lambda p: qg_potential_vorticity(
                p,
                f0=f0,
                beta=beta,
                dx=grid2d.spacing("x"),
                dy=grid2d.spacing("y"),
                y=Y,
                y0=y0,
            )
        )
        result = qg_pv(psi)
        # Both layers: laplacian = 1.0, q = 1.0/f0 = 1.0
        np.testing.assert_allclose(result[0, 1:-1, 1:-1], 1.0, rtol=1e-5)
        np.testing.assert_allclose(result[1, 1:-1, 1:-1], 1.0, rtol=1e-5)


# ======================================================================
# Domain-integrated diagnostics (Issue #73)
# ======================================================================


class TestTotalEnergy:
    def test_known_value(self, grid2d):
        ke = jnp.ones((grid2d.Ny, grid2d.Nx))
        ape = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = area_sum(ke + ape, grid2d)
        # Interior is 8x8, each cell = 2 * dx * dy = 2 * 0.125 * 0.125
        n_interior = 8 * 8
        expected = 2.0 * n_interior * grid2d.spacing("x") * grid2d.spacing("y")
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_zero_fields(self, grid2d):
        z = jnp.zeros((grid2d.Ny, grid2d.Nx))
        result = area_sum(z + z, grid2d)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)


class TestTotalEnstrophy:
    def test_known_value(self, grid2d):
        ens = 3.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        result = area_sum(ens, grid2d)
        n_interior = 8 * 8
        expected = 3.0 * n_interior * grid2d.spacing("x") * grid2d.spacing("y")
        np.testing.assert_allclose(result, expected, rtol=1e-5)


# ======================================================================
# Vertical velocity (Issue #82)
# ======================================================================


class TestVerticalVelocity:
    """``w[k]`` on the top face of ``T[k]``, same shape as ``Mask3D.w`` (#290, #210)."""

    def test_output_shape(self, grid3d):
        u = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        w = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        assert w.shape == (grid3d.Nz, grid3d.Ny, grid3d.Nx)

    def test_zero_divergence(self, grid3d):
        """Non-divergent flow => w = 0 everywhere."""
        u = jnp.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        w = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        np.testing.assert_allclose(w, 0.0, atol=1e-10)

    def test_floor_and_outside_slab_zero(self, grid3d):
        """w[0] is the rigid floor and w[Nz-1] is outside the domain: both zero."""
        x = jnp.arange(grid3d.Nx, dtype=float) * grid3d.spacing("x")
        u = jnp.broadcast_to(x, (grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        w = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        np.testing.assert_array_equal(w[0], 0.0)
        np.testing.assert_array_equal(w[-1], 0.0)

    def test_known_w_uniform_divergence(self, grid3d):
        """Uniform du/dx = c on the physical levels => w[k] = -c k dz, k = 1..Nz-2."""
        c = 2.0
        x = jnp.arange(grid3d.Nx, dtype=float) * grid3d.spacing("x")
        u = jnp.broadcast_to(c * x, (grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        w = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        for k in range(1, grid3d.Nz - 1):
            np.testing.assert_allclose(
                w[k, 1:-1, 1:-1],
                -k * c * grid3d.spacing("z"),
                rtol=1e-12,
                err_msg=f"w[{k}]",
            )

    def test_z_ghost_slabs_are_not_read(self, grid3d):
        """BC-filled (non-zero, divergent) z-ghosts leave w unchanged (#290)."""
        x = jnp.arange(grid3d.Nx, dtype=float) * grid3d.spacing("x")
        y = jnp.arange(grid3d.Ny, dtype=float)[:, None] * grid3d.spacing("y")
        u = jnp.broadcast_to(x, (grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        w_ref = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        # put a strongly divergent field in both z-ghost slabs
        junk_u = 7.0 * x**2 + 3.0 * y
        junk_v = -5.0 * y**3 + x
        u_g = u.at[0].set(junk_u).at[-1].set(-junk_u)
        v_g = v.at[0].set(junk_v).at[-1].set(2.0 * junk_v)
        w = vertical_velocity(
            u_g, v_g, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        np.testing.assert_array_equal(w, w_ref)
        # the issue's repro: du/dx = 1 everywhere, w[1] = -dz (not -2 dz)
        np.testing.assert_allclose(w[1, 2, 2], -grid3d.spacing("z"), rtol=1e-12)

    def test_mask3d(self, grid3d):
        """Mask3D: dry columns have zero divergence; output zeroed on dry W-faces."""
        x = jnp.arange(grid3d.Nx, dtype=float) * grid3d.spacing("x")
        u = jnp.broadcast_to(x, (grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.zeros((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        wet = np.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx), dtype=bool)
        wet[:, :, :3] = False  # a land block on the west side, all depths
        mask = Mask3D.from_mask(wet)
        w = vertical_velocity(
            u,
            v,
            grid3d.spacing("x"),
            grid3d.spacing("y"),
            grid3d.spacing("z"),
            mask=mask,
        )
        assert w.shape == mask.wet(at="W").shape
        np.testing.assert_array_equal(np.asarray(w)[~np.asarray(mask.wet(at="W"))], 0.0)
        # = the unmasked result on the masked velocities (no flow through the
        # coast faces), zeroed on dry W-faces
        w_ref = vertical_velocity(
            u * mask.wet(at="U"),
            v * mask.wet(at="V"),
            grid3d.spacing("x"),
            grid3d.spacing("y"),
            grid3d.spacing("z"),
        )
        np.testing.assert_allclose(
            jnp.where(mask.wet(at="W"), w_ref, 0.0), w, rtol=0, atol=1e-14
        )
        w_all = vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        # an all-ocean mask equals mask=None
        ocean = Mask3D.from_mask(np.ones_like(wet))
        np.testing.assert_array_equal(
            vertical_velocity(
                u,
                v,
                grid3d.spacing("x"),
                grid3d.spacing("y"),
                grid3d.spacing("z"),
                mask=ocean,
            )[1:-1, 1:-1, 1:-1],
            w_all[1:-1, 1:-1, 1:-1],
        )

    def test_mask3d_nan_land_stays_finite(self, grid3d):
        """NaN on dry faces never reaches a wet W-face (contract 3)."""
        x = jnp.arange(grid3d.Nx, dtype=float) * grid3d.spacing("x")
        wet = np.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx), dtype=bool)
        wet[:, :, :3] = False
        mask = Mask3D.from_mask(wet)
        u = jnp.where(mask.wet(at="U"), jnp.broadcast_to(x, wet.shape), jnp.nan)
        v = jnp.where(mask.wet(at="V"), 0.0, jnp.nan)
        w = vertical_velocity(
            u,
            v,
            grid3d.spacing("x"),
            grid3d.spacing("y"),
            grid3d.spacing("z"),
            mask=mask,
        )
        assert bool(jnp.all(jnp.isfinite(w)))
        grad = jax.grad(
            lambda a: vertical_velocity(
                a,
                v,
                grid3d.spacing("x"),
                grid3d.spacing("y"),
                grid3d.spacing("z"),
                mask=mask,
            ).sum()
        )(u)
        assert bool(jnp.all(jnp.isfinite(grad)))


# ======================================================================
# Standalone vorticity functions (Issue #73)
# ======================================================================


class TestRelativeVorticityCgrid:
    def test_output_shape(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = Difference2D(grid=grid2d).curl(u, v)
        assert result.shape == (grid2d.Ny, grid2d.Nx)

    def test_irrotational_field(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result = Difference2D(grid=grid2d).curl(u, v)
        np.testing.assert_allclose(result[1:-1, 1:-1], 0.0, atol=1e-10)

    def test_solid_body_rotation(self, grid2d):
        """u = -c*y, v = c*x => zeta = 2c."""
        c = 1.5
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        u = jnp.broadcast_to(-c * y[:, None], (grid2d.Ny, grid2d.Nx))
        v = jnp.broadcast_to(c * x, (grid2d.Ny, grid2d.Nx))
        result = Difference2D(grid=grid2d).curl(u, v)
        np.testing.assert_allclose(result[1:-1, 1:-1], 2.0 * c, rtol=1e-5)

    def test_ghost_ring_zero(self, grid2d):
        c = 1.0
        x = jnp.arange(grid2d.Nx, dtype=float) * grid2d.spacing("x")
        y = jnp.arange(grid2d.Ny, dtype=float) * grid2d.spacing("y")
        u = jnp.broadcast_to(-c * y[:, None], (grid2d.Ny, grid2d.Nx))
        v = jnp.broadcast_to(c * x, (grid2d.Ny, grid2d.Nx))
        result = Difference2D(grid=grid2d).curl(u, v)
        np.testing.assert_allclose(result[0, :], 0.0, atol=1e-10)
        np.testing.assert_allclose(result[-1, :], 0.0, atol=1e-10)


class TestPotentialVorticity:
    def test_known_value(self):
        omega = 2.0 * jnp.ones((10, 10))
        f = 1.0 * jnp.ones((10, 10))
        h = 3.0 * jnp.ones((10, 10))
        result = potential_vorticity(omega, f, h)
        # (2 + 1) / 3 = 1
        np.testing.assert_allclose(result, 1.0, rtol=1e-5)

    def test_zero_h_gives_nan(self):
        omega = jnp.ones((5, 5))
        f = jnp.ones((5, 5))
        h = jnp.zeros((5, 5))
        result = potential_vorticity(omega, f, h)
        assert jnp.all(jnp.isnan(result))

    def test_zero_vorticity(self):
        omega = jnp.zeros((5, 5))
        f = 2.0 * jnp.ones((5, 5))
        h = 4.0 * jnp.ones((5, 5))
        result = potential_vorticity(omega, f, h)
        np.testing.assert_allclose(result, 0.5, rtol=1e-5)


# ======================================================================
# Mask support tests
# ======================================================================


class TestMaskSupport:
    """The functional diagnostic helpers are mask-free per #209.

    Callers apply masks at the call site:
    ``ke_masked = kinetic_energy(u, v) * mask``
    These tests pin that call-site convention.
    """

    def test_kinetic_energy_masked_at_call_site(self, grid2d):
        u = 3.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        v = 3.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        mask = jnp.zeros((grid2d.Ny, grid2d.Nx))
        result = kinetic_energy(u, v, grid2d) * mask
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_kinetic_energy_all_ones_mask_noop(self, grid2d):
        u = 3.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        v = 3.0 * jnp.ones((grid2d.Ny, grid2d.Nx))
        mask = jnp.ones((grid2d.Ny, grid2d.Nx))
        result_nomask = kinetic_energy(u, v, grid2d)
        result_mask = kinetic_energy(u, v, grid2d) * mask
        np.testing.assert_allclose(result_mask, result_nomask, atol=1e-10)

    def test_enstrophy_masked_at_call_site(self):
        omega = 4.0 * jnp.ones((10, 10))
        mask = jnp.zeros((10, 10))
        result = enstrophy(omega) * mask
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_potential_enstrophy_masked_at_call_site(self):
        q = 2.0 * jnp.ones((10, 10))
        h = 3.0 * jnp.ones((10, 10))
        mask = jnp.zeros((10, 10))
        result = potential_enstrophy(q, h) * mask
        np.testing.assert_allclose(result, 0.0, atol=1e-10)


# ======================================================================
# JIT compatibility tests
# ======================================================================


class TestJITCompatibility:
    def test_kinetic_energy_jit(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        result_eager = kinetic_energy(u, v, grid2d)
        result_jit = jax.jit(kinetic_energy)(u, v, grid2d)
        np.testing.assert_allclose(result_jit, result_eager, atol=1e-10)

    def test_relative_vorticity_jit(self, grid2d):
        u = jnp.ones((grid2d.Ny, grid2d.Nx))
        v = jnp.ones((grid2d.Ny, grid2d.Nx))
        fn = lambda u, v: Difference2D(grid=grid2d).curl(u, v)
        result_eager = fn(u, v)
        result_jit = jax.jit(fn)(u, v)
        np.testing.assert_allclose(result_jit, result_eager, atol=1e-10)

    def test_enstrophy_jit(self):
        omega = jnp.ones((10, 10))
        result_eager = enstrophy(omega)
        result_jit = jax.jit(enstrophy)(omega)
        np.testing.assert_allclose(result_jit, result_eager, atol=1e-10)

    def test_qg_pv_jit(self, grid2d):
        psi = jnp.ones((grid2d.Ny, grid2d.Nx))
        y = jnp.zeros((grid2d.Ny, grid2d.Nx))
        fn = lambda p: qg_potential_vorticity(
            p,
            f0=1.0,
            beta=0.0,
            dx=grid2d.spacing("x"),
            dy=grid2d.spacing("y"),
            y=y,
            y0=0.0,
        )
        result_eager = fn(psi)
        result_jit = jax.jit(fn)(psi)
        np.testing.assert_allclose(result_jit, result_eager, atol=1e-10)

    def test_vertical_velocity_jit(self, grid3d):
        u = jnp.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        v = jnp.ones((grid3d.Nz, grid3d.Ny, grid3d.Nx))
        fn = lambda u, v: vertical_velocity(
            u, v, grid3d.spacing("x"), grid3d.spacing("y"), grid3d.spacing("z")
        )
        result_eager = fn(u, v)
        result_jit = jax.jit(fn)(u, v)
        np.testing.assert_allclose(result_jit, result_eager, atol=1e-10)


# ======================================================================
# Conservation tests (Issue #73)
# ======================================================================


class TestConservation:
    def test_enstrophy_conservation_arakawa_jacobian(self):
        """Arakawa Jacobian conserves enstrophy: sum(q * J(psi, q)) = 0.

        The Arakawa Jacobian has the property that the sum of
        q * J(psi, q) over the domain vanishes (enstrophy conservation).
        Uses float64 to verify the property at near-machine-epsilon precision.
        """
        N = 16
        dx = dy = 1.0 / N
        Ny = Nx = N + 2  # including ghost ring
        key = jax.random.PRNGKey(42)
        k1, k2 = jax.random.split(key)
        # Random smooth fields with zero ghost ring (float64 for precision)
        psi = jnp.zeros((Ny, Nx), dtype=jnp.float64)
        q = jnp.zeros((Ny, Nx), dtype=jnp.float64)
        psi = psi.at[1:-1, 1:-1].set(jax.random.normal(k1, (N, N), dtype=jnp.float64))
        q = q.at[1:-1, 1:-1].set(jax.random.normal(k2, (N, N), dtype=jnp.float64))
        # Arakawa Jacobian, on the interior (N, N)
        J = arakawa_jacobian(psi, q, CartesianCGrid2D.from_interior(N, N, 1.0, 1.0))[
            1:-1, 1:-1
        ]
        # Enstrophy conservation: sum(q_interior * J) ~ 0
        # J has shape (N, N), matching q[1:-1, 1:-1]
        q_int = q[1:-1, 1:-1]
        assert J.shape == q_int.shape, f"{J.shape} != {q_int.shape}"
        ens_tendency = jnp.sum(q_int * J) * dx * dy
        np.testing.assert_allclose(ens_tendency, 0.0, atol=1e-10)

    def test_energy_conservation_arakawa_jacobian(self):
        """Arakawa Jacobian conserves energy: sum(psi * J(psi, q)) = 0."""
        N = 16
        dx = dy = 1.0 / N
        Ny = Nx = N + 2
        key = jax.random.PRNGKey(123)
        k1, k2 = jax.random.split(key)
        psi = jnp.zeros((Ny, Nx), dtype=jnp.float64)
        q = jnp.zeros((Ny, Nx), dtype=jnp.float64)
        psi = psi.at[1:-1, 1:-1].set(jax.random.normal(k1, (N, N), dtype=jnp.float64))
        q = q.at[1:-1, 1:-1].set(jax.random.normal(k2, (N, N), dtype=jnp.float64))
        J = arakawa_jacobian(psi, q, CartesianCGrid2D.from_interior(N, N, 1.0, 1.0))[
            1:-1, 1:-1
        ]
        psi_int = psi[1:-1, 1:-1]
        energy_tendency = jnp.sum(psi_int * J) * dx * dy
        np.testing.assert_allclose(energy_tendency, 0.0, atol=1e-10)


# ======================================================================
# Smagorinsky diffusivity
# ======================================================================

INSIDE = (..., slice(1, -1), slice(1, -1))


@pytest.fixture
def oblong():
    """Δx = 2, Δy = 3, so a swapped spacing shows."""
    return CartesianCGrid2D.from_interior(8, 6, 16.0, 18.0)


def _flow(grid, u, v):
    """u(x, y) at U and v(x, y) at V, ghost ring included."""
    points = {
        at: np.meshgrid(grid.coords("x", at=at), grid.coords("y", at=at))
        for at in ("U", "V")
    }
    return jnp.asarray(u(*points["U"])), jnp.asarray(v(*points["V"]))


class TestSmagorinskyDiffusivity:
    @pytest.mark.parametrize(
        ("u", "v"),
        [
            (lambda x, y: 5.0 + 0 * x, lambda x, y: -2.0 + 0 * x),
            (lambda x, y: -0.3 * y, lambda x, y: 0.3 * x),
            (lambda x, y: 0.3 * x, lambda x, y: 0.3 * y),
        ],
        ids=["uniform", "rotation", "divergence"],
    )
    def test_no_deformation_gives_zero(self, oblong, u, v):
        # a strain of rounding size, not exactly 0, is enough to pass √
        out = smagorinsky_diffusivity(*_flow(oblong, u, v), oblong)
        np.testing.assert_allclose(out, 0.0, atol=1e-12)

    def test_linear_flow(self, oblong):
        # σₙ = 0.4 + 0.1 and σₛ = 0.7 + 0.5 everywhere
        u, v = _flow(
            oblong, lambda x, y: 0.4 * x + 0.5 * y, lambda x, y: 0.7 * x - 0.1 * y
        )
        out = smagorinsky_diffusivity(u, v, oblong, c_s=0.3)
        np.testing.assert_allclose(out[INSIDE], 0.3**2 * 2.0 * 3.0 * 1.3, rtol=1e-12)
        # the ghost ring stays 0
        assert not jnp.any(out.at[INSIDE].set(0.0))

    def test_squares_the_shear_before_averaging(self, oblong):
        """A checkerboard in σₛ, which strain_rate_squared averages away."""
        j, i = np.indices(oblong.shape)
        # v[j+½, i] with δₓv = ±1 alternating in both directions
        v = jnp.asarray((-1.0) ** (i + j) * 0.5 * 2.0)
        u = jnp.zeros_like(v)
        shear = np.diff(np.asarray(v), axis=1)[:-1] / 2.0
        np.testing.assert_allclose(np.abs(shear), 1.0)
        normal = np.asarray(tensor_strain(u, v, oblong))[INSIDE]
        np.testing.assert_allclose(
            strain_rate_squared(u, v, oblong)[INSIDE], normal**2, rtol=1e-12
        )
        np.testing.assert_allclose(
            smagorinsky_diffusivity(u, v, oblong, c_s=1.0)[INSIDE],
            6.0 * np.sqrt(normal**2 + 1.0),
            rtol=1e-12,
        )

    def test_gradient_is_finite_at_rest(self, oblong):
        u, v = jnp.full(oblong.shape, 5.0), jnp.full(oblong.shape, 1.0)

        def total(u, v):
            return smagorinsky_diffusivity(u, v, oblong).sum()

        for gradient in jax.grad(total, argnums=(0, 1))(u, v):
            np.testing.assert_array_equal(gradient, 0.0)

    @pytest.mark.parametrize("op", [smagorinsky_diffusivity, strain_rate_squared])
    @pytest.mark.parametrize("masked", [False, True])
    def test_3d_is_level_by_level(self, op, masked):
        grid = CartesianCGrid3D.from_interior(8, 6, 4, 16.0, 18.0, 4.0)
        level = CartesianCGrid2D.from_interior(8, 6, 16.0, 18.0)
        rng = np.random.default_rng(0)
        u, v = (jnp.asarray(rng.normal(size=grid.shape)) for _ in range(2))
        wet = rng.random(level.shape) > 0.2
        mask3 = mask2 = None
        if masked:
            mask2 = Mask2D.from_grid(level, wet)
            mask3 = Mask3D.from_grid(grid, np.broadcast_to(wet, grid.shape))
        out = op(u, v, grid, mask=mask3)
        for k in range(1, grid.Nz - 1):
            np.testing.assert_allclose(
                out[k], op(u[k], v[k], level, mask=mask2), rtol=1e-12
            )
        np.testing.assert_array_equal(out[0], 0.0)
        np.testing.assert_array_equal(out[-1], 0.0)
