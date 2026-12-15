"""One axis-generic upwind reconstruction (#464).

Every ``Reconstruction1D/2D/3D`` method (including the masked 2-D ones and the
four TVD limiters) and the old ``reconstruct(q, u, dim, method, num_pts)`` call,
now ``reconstruct(q, u, axis=, scheme=)``, were recorded before the rewrite in ``data/reconstruction_frozen.npz``; they must
still return the recorded arrays bit for bit. WENO-7 and WENO-9 take the faces
next to the walls of both signs from one call of the left kernel since #550, so
those differ from the record by rounding.
"""

from __future__ import annotations

import re

import _reconstruction_cases as cases
import gridax
import numpy as np
import pytest
from gridax.schemes import TVD, WENO, Centred, Upwind


try:
    import jax
    import jax.numpy as jnp
except ImportError:  # the gridax-numpy-only CI job
    jax = jnp = None

FROZEN = np.load(cases.FROZEN)
CALLS = dict(cases.cases())
RECORDED = sorted(name for name in CALLS if name in FROZEN.files)


def test_every_recorded_call_still_exists() -> None:
    gone = {n for n in FROZEN.files if n.startswith("3d.") and "_masked" in n}
    assert set(FROZEN.files) - gone <= set(CALLS)
    assert len(FROZEN.files) == 110


#: The records of WENO-7 and WENO-9, whose end faces are mirrored kernels (#550).
MIRRORED = re.compile(r"^\dd\.weno[79]_[xy]$")


@pytest.mark.parametrize("name", RECORDED)
def test_calls_equal_the_record(name: str) -> None:
    got = np.asarray(CALLS[name]())
    if MIRRORED.match(name):
        scale = np.abs(FROZEN[name]).max()
        np.testing.assert_allclose(got, FROZEN[name], rtol=0, atol=1e-14 * scale)
    else:
        np.testing.assert_array_equal(got, FROZEN[name])


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("axis", [-1, -2])
def test_three_dimensions_are_levels(order: int, axis: int) -> None:
    rng = np.random.default_rng(order)
    h, u = rng.standard_normal((2, 5, 10, 12))
    got = cases.flux(h, u, axis=axis, scheme=Upwind(order))
    for level in range(1, 4):
        want = cases.flux(h[level], u[level], axis=axis, scheme=Upwind(order))
        np.testing.assert_array_equal(got[level], want)
    np.testing.assert_array_equal(got[[0, -1]], 0.0)


@pytest.mark.parametrize(
    "scheme",
    [
        Upwind(1),
        Upwind(3),
        Centred(),
        WENO(5),
        WENO(5, "z"),
        TVD("van_leer"),
    ],
    ids=repr,
)
@pytest.mark.parametrize("axis", [-1, -2, -3])
def test_any_axis_of_a_3d_array(scheme, axis: int) -> None:
    # along z too, which no class method offers: the same as moving z last
    rng = np.random.default_rng(-axis)
    q, u = rng.standard_normal((2, 8, 9, 10))
    got = cases.flux(q, u, axis=axis, scheme=scheme)
    moved = cases.flux(
        np.moveaxis(q, axis, -1), np.moveaxis(u, axis, -1), axis=-1, scheme=scheme
    )
    np.testing.assert_array_equal(got, np.moveaxis(moved, -1, axis))


@pytest.mark.parametrize(
    ("scheme", "order"),
    [
        (WENO(5), 5),
        (WENO(5, "z"), 5),
        (Upwind(3), 3),
        (Upwind(5), 5),
    ],
    ids=repr,
)
def test_orders_away_from_the_walls(scheme, order: int) -> None:
    # cell averages of sin(2 pi x + 0.7) on [0, 1], positive velocity; faces 6 from a wall
    def error(n: int) -> float:
        dx = 1.0 / (n - 2)
        edges = (np.arange(n + 1) - 1) * dx
        averages = (
            np.cos(2 * np.pi * edges[:-1] + 0.7) - np.cos(2 * np.pi * edges[1:] + 0.7)
        ) / (2 * np.pi * dx)
        flux = cases.flux(averages, np.ones(n), axis=-1, scheme=scheme)[1:-1]
        exact = np.sin(2 * np.pi * edges[2:-1] + 0.7)
        return np.abs(flux - exact)[6:-6].max()

    assert np.log2(error(66) / error(130)) == pytest.approx(order, abs=0.3)


def test_argument_errors() -> None:
    grid = gridax.CartesianCGrid2D.from_interior(4, 4, 1.0, 1.0)
    q = np.zeros((6, 6))
    with pytest.raises(TypeError, match="scheme"):
        gridax.reconstruct(q, q, grid, axis="x")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match=r"gridax\.schemes"):
        gridax.reconstruct(q, q, grid, axis="x", scheme="weno5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="axis"):
        gridax.reconstruct(q, q, grid, axis="z", scheme=WENO(5))
    with pytest.raises(ValueError, match="WENO-Z goes up to order 9"):
        WENO(11, "z")
    with pytest.raises(ValueError, match="limiter"):
        TVD("koren")
    with pytest.raises(ValueError, match="order"):
        Upwind(4)  # type: ignore[arg-type]


def test_tier_sizes_are_the_mask_hierarchy() -> None:
    # the default sizes of mask.tiers: 2, 4, 6, 8, 10
    assert [tier.size for tier in WENO(9).tiers()] == [10, 8, 6, 4, 2]
    assert [tier.size for tier in Upwind(2).tiers()] == [4, 2]
    assert [tier.size for tier in TVD().tiers()] == [4, 2]


@pytest.mark.skipif(jax is None, reason="JAX is not installed")
@pytest.mark.parametrize("scheme", [WENO(5), TVD("superbee")], ids=repr)
def test_jit_matches_eager(scheme) -> None:
    rng = np.random.default_rng(2)
    q, u = (jnp.asarray(a, dtype=jnp.float32) for a in rng.standard_normal((2, 10, 12)))

    def flux(q, u):
        return cases.flux(q, u, axis=-2, scheme=scheme)

    np.testing.assert_allclose(
        np.asarray(jax.jit(flux)(q, u)), np.asarray(flux(q, u)), rtol=1e-5, atol=1e-6
    )
