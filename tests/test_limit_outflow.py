"""`limit_outflow`: no cell gives away more than it holds, and nothing is lost."""

from __future__ import annotations

from typing import Any

import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax.schemes import TVD, WENO, Centred, Scheme, Upwind


PERIODIC = gridax.BC.periodic("x", "y")
N = 24
CARTESIAN = gridax.CartesianCGrid2D.from_interior(N, N, 1.0, 1.0)
SPHERE = gridax.SphericalCGrid2D.from_interior(
    N, N - 4, (0.0, 60.0), (-70.0, 70.0), R=2.0
)
SCHEMES = [Upwind(1), TVD("van_leer"), Upwind(3), WENO(5), Centred(2)]
#: Rounding, relative to a field of zeros and ones.
TINY = 1e-14


def flow(grid: Any, courant: float, seed: int) -> tuple[Any, Any, Any, float]:
    """Zeros and ones, a divergent random flow, and the step of a Courant number."""
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.integers(0, 2, grid.shape), dtype=float)
    u, v = (jnp.asarray(rng.normal(size=grid.shape)) for _ in range(2))
    speed = (jnp.abs(u) + jnp.abs(v)).max()
    # the narrowest cell on a plane; on the sphere the rows of the mid-latitudes
    width = min(np.median(grid.spacing(axis, at="T")) for axis in ("x", "y"))
    return q, u, v, float(courant * width / speed)


def fluxes(q: Any, u: Any, v: Any, grid: Any, scheme: Scheme, **kwargs: Any) -> Any:
    return tuple(
        gridax.reconstruct(q, c, grid, axis=axis, scheme=scheme, **kwargs)
        for axis, c in (("x", u), ("y", v))
    )


def step(q: Any, flux: Any, grid: Any, dt: float, mask: Any = None) -> Any:
    return q - dt * gridax.divergence(*flux, grid, mask=mask)


def lowest(q: Any, grid: Any) -> float:
    return float(gridax.interior(q, grid).min())


@pytest.mark.parametrize("courant", [0.2, 0.45, 0.9, 5.0])
@pytest.mark.parametrize("scheme", SCHEMES, ids=repr)
def test_a_periodic_step_stays_positive_and_keeps_the_total(
    scheme: Scheme, courant: float
) -> None:
    q, u, v, dt = flow(CARTESIAN, courant, seed=0)
    flux = fluxes(q, u, v, CARTESIAN, scheme, bc=PERIODIC)
    limited = gridax.limit_outflow(*flux, q, CARTESIAN, dt=dt, bc=PERIODIC)
    out = step(q, limited, CARTESIAN, dt)
    assert lowest(out, CARTESIAN) >= -TINY
    before, after = (gridax.interior(f, CARTESIAN).sum() for f in (q, out))
    assert abs(after / before - 1.0) < TINY


@pytest.mark.parametrize("scheme", [Upwind(3), WENO(5)], ids=repr)
def test_the_unlimited_step_goes_negative(scheme: Scheme) -> None:
    """What the limiter is for, at a step where first-order upwind is safe."""
    q, u, v, dt = flow(CARTESIAN, 0.2, seed=0)
    flux = fluxes(q, u, v, CARTESIAN, scheme, bc=PERIODIC)
    assert lowest(step(q, flux, CARTESIAN, dt), CARTESIAN) < -0.01


@pytest.mark.parametrize("masked", [False, True], ids=["open", "islands"])
@pytest.mark.parametrize("grid", [CARTESIAN, SPHERE], ids=["plane", "sphere"])
def test_a_closed_basin_stays_positive_and_keeps_the_total(
    grid: Any, masked: bool
) -> None:
    q, u, v, dt = flow(grid, 2.0, seed=1)
    wet = np.random.default_rng(2).random(grid.shape) > 0.2 * masked
    wet[0], wet[-1], wet[:, 0], wet[:, -1] = False, False, False, False
    mask = gridax.Mask2D.from_grid(grid, wet)
    q = gridax.apply_mask(q, mask, at="T")
    flux = fluxes(q, u, v, grid, Upwind(3), mask=mask)
    limited = gridax.limit_outflow(*flux, q, grid, dt=dt, mask=mask)
    out = step(q, limited, grid, dt, mask)
    assert lowest(step(q, flux, grid, dt, mask), grid) < -0.1
    assert lowest(out, grid) >= -TINY
    before, after = (gridax.area_sum(f, grid, mask=mask) for f in (q, out))
    assert abs(after / before - 1.0) < TINY


def test_by_hand() -> None:
    """A cell that holds 1 and would lose 3 + 1 keeps the ratio of its fluxes."""
    grid = gridax.CartesianCGrid2D.from_interior(3, 3, 3.0, 3.0)
    q, flux_x, flux_y = (np.zeros(grid.shape) for _ in range(3))
    q[2, 2] = 1.0
    flux_x[2, 2] = 3.0  # out, to the east
    flux_y[1, 2] = -1.0  # out, to the south
    flux_y[2, 2] = -7.0  # in, from a cell that holds nothing
    x, y = gridax.limit_outflow(flux_x, flux_y, q, grid, dt=1.0)
    assert (x[2, 2], y[1, 2], y[2, 2]) == (0.75, -0.25, 0.0)


def test_fluxes_that_leave_enough_are_the_same_bits() -> None:
    q, u, v, dt = flow(CARTESIAN, 0.2, seed=3)
    q = q + 10.0
    flux = fluxes(q, u, v, CARTESIAN, WENO(5))
    limited = gridax.limit_outflow(*flux, q, CARTESIAN, dt=dt)
    for a, b in zip(limited, flux, strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_edge_faces_of_an_open_domain() -> None:
    """The inflow is the caller's; the outflow is limited by the edge cell."""
    grid = gridax.CartesianCGrid2D.from_interior(3, 3, 3.0, 3.0)
    q, zero = np.zeros(grid.shape), np.zeros(grid.shape)
    q[2, 3] = 1.0
    flux_x = zero.copy()
    flux_x[2, 0], flux_x[2, 3] = 5.0, 5.0
    x, _ = gridax.limit_outflow(flux_x, zero, q, grid, dt=1.0)
    assert (x[2, 0], x[2, 3]) == (5.0, 1.0)


def test_it_limits_any_flux() -> None:
    """Diffusion with a step four times its limit."""
    q, *_ = flow(CARTESIAN, 1.0, seed=4)
    dt = 1.0 / N**2
    down = tuple(-f for f in gridax.diffusive_fluxes(q, CARTESIAN, kappa=1.0))
    assert lowest(step(q, down, CARTESIAN, dt), CARTESIAN) < -0.1
    limited = gridax.limit_outflow(*down, q, CARTESIAN, dt=dt)
    assert lowest(step(q, limited, CARTESIAN, dt), CARTESIAN) >= -TINY


def test_layers_and_single_precision() -> None:
    parts = [flow(CARTESIAN, 0.9, seed=s) for s in (5, 6)]
    q, u, v = (jnp.stack([p[k] for p in parts]).astype("float32") for k in range(3))
    dt = parts[0][3]
    flux = fluxes(q, u, v, CARTESIAN, Upwind(3))
    limited = gridax.limit_outflow(*flux, q, CARTESIAN, dt=dt)
    for k in range(2):
        one = gridax.limit_outflow(flux[0][k], flux[1][k], q[k], CARTESIAN, dt=dt)
        for a, b in zip(limited, one, strict=True):
            assert a.dtype == b.dtype == jnp.float32
            np.testing.assert_array_equal(a[k], b)


def test_the_gradient_is_finite_with_empty_cells() -> None:
    q, u, v, dt = flow(CARTESIAN, 0.9, seed=7)

    def loss(q: Any, u: Any, dt: Any) -> Any:
        flux = fluxes(q, u, v, CARTESIAN, Upwind(3), bc=PERIODIC)
        limited = gridax.limit_outflow(*flux, q, CARTESIAN, dt=dt, bc=PERIODIC)
        return (gridax.interior(step(q, limited, CARTESIAN, dt), CARTESIAN) ** 2).sum()

    for slope in jax.jit(jax.grad(loss, (0, 1, 2)))(q, u, dt):
        assert np.isfinite(slope).all()


@pytest.mark.parametrize("scheme", [Upwind(3), WENO(5)], ids=repr)
def test_the_gradient_is_finite_in_a_vanishing_tail(scheme: Scheme) -> None:
    """In float32 the square of what a cell of the tail gives away underflows."""
    x, y = (CARTESIAN.coords(axis, at="T") for axis in ("x", "y"))
    r2 = (x - 0.5) ** 2 + (y[:, None] - 0.5) ** 2
    q = jnp.asarray(np.exp(-0.5 * r2 / 0.05**2), dtype="float32")
    u = jnp.ones_like(q)

    def loss(q: Any, u: Any) -> Any:
        flux = fluxes(q, u, u, CARTESIAN, scheme, bc=PERIODIC)
        limited = gridax.limit_outflow(*flux, q, CARTESIAN, dt=0.01, bc=PERIODIC)
        return (step(q, limited, CARTESIAN, 0.01) ** 2).sum()

    for slope in jax.jit(jax.grad(loss, (0, 1)))(q, u):
        assert np.isfinite(slope).all()


def test_numpy_fields_with_a_traced_step() -> None:
    q = np.ones(CARTESIAN.shape)
    flux, _ = jax.jit(lambda dt: gridax.limit_outflow(q, q, q, CARTESIAN, dt=dt))(9.0)
    assert np.isfinite(flux).all()
