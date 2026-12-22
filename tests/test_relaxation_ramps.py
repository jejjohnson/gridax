"""Ramps, sponges on chosen walls, and the distance to the coast."""

import numpy as np
import pytest
from geophysix.earth import great_circle_distance, sphere
from gridax import (
    CartesianAGrid2D,
    SphericalAGrid2D,
    distance_to_coast,
    make_sponge,
    ramp,
)


PROFILES = ["linear", "cosine", "tanh"]


class TestRamp:
    @pytest.mark.parametrize("profile", PROFILES)
    def test_rises_from_zero_to_one_and_stays(self, profile):
        r = ramp(np.linspace(0.0, 1.0, 50), profile)
        assert r[0] == 0.0
        assert r[-1] == pytest.approx(1.0, abs=1e-15)
        assert (np.diff(r) > 0).all()
        np.testing.assert_allclose(ramp(np.array([1.5, np.inf]), profile), 1.0)

    def test_values_at_a_quarter(self):
        s = np.array([0.25])
        assert ramp(s, "linear")[0] == 0.25
        assert ramp(s, "cosine")[0] == pytest.approx(0.5 - np.sqrt(0.125))
        assert ramp(s, "tanh")[0] == pytest.approx(np.tanh(0.75) / np.tanh(3.0))

    def test_unknown_profile(self):
        with pytest.raises(ValueError, match="profile"):
            ramp(np.zeros(2), "quadratic")


class TestSpongeProfilesAndWalls:
    @pytest.mark.parametrize("profile", PROFILES)
    def test_profile_along_one_axis(self, profile):
        s = make_sponge((21,), 5, profile)
        assert s.dtype == np.float32
        np.testing.assert_allclose(s[:6], ramp(np.arange(6) / 5, profile), rtol=1e-6)
        np.testing.assert_allclose(s, s[::-1], rtol=1e-6)

    def test_all_walls_is_the_default(self):
        walls = ((True, True), (True, True))
        np.testing.assert_array_equal(
            make_sponge((9, 12), 3, walls=walls), make_sponge((9, 12), 3)
        )

    def test_only_the_named_walls_damp(self):
        s = make_sponge((20, 30), 4, walls=((True, False), (False, True)))
        np.testing.assert_array_equal(s[0], 0.0)
        np.testing.assert_array_equal(s[:, -1], 0.0)
        np.testing.assert_array_equal(s[4:, :-4], 1.0)

    def test_no_wall_damps_nothing(self):
        s = make_sponge((5, 6), 2, walls=((False, False), (False, False)))
        np.testing.assert_array_equal(s, 1.0)


class TestDistanceToCoast:
    def test_cells_that_are_not_square(self):
        grid = CartesianAGrid2D.from_interior(7, 5, 7 * 3.0, 5 * 4.0)
        wet = np.ones((5, 7), dtype=bool)
        wet[2, 3] = False
        j, i = np.indices(wet.shape)
        expected = np.hypot(4.0 * (j - 2), 3.0 * (i - 3))
        np.testing.assert_allclose(distance_to_coast(wet, grid), expected)

    def test_irregular_axes(self):
        x, y = np.array([0.0, 1.0, 3.0, 7.0]), np.array([0.0, 2.0])
        grid = CartesianAGrid2D.from_coords(y=y, x=x)
        wet = np.ones((2, 4), dtype=bool)
        wet[:, 0] = False
        np.testing.assert_allclose(distance_to_coast(wet, grid), [x, x])

    def test_a_periodic_axis_wraps(self):
        flat = CartesianAGrid2D.from_interior(10, 2, 10.0, 2.0)
        grid = CartesianAGrid2D.from_interior(10, 2, 10.0, 2.0, periodic=("x",))
        wet = np.ones((2, 10), dtype=bool)
        wet[:, 0] = False
        np.testing.assert_allclose(
            distance_to_coast(wet, grid)[0], [0, 1, 2, 3, 4, 5, 4, 3, 2, 1]
        )
        assert distance_to_coast(wet, flat)[0, -1] == 9.0

    def test_a_periodic_axis_of_one_point(self):
        grid = CartesianAGrid2D.from_interior(4, 1, 4.0, 1.0, periodic=("y",))
        wet = np.array([[False, True, True, True]])
        np.testing.assert_allclose(distance_to_coast(wet, grid), [[0, 1, 2, 3]])

    def test_great_circles_across_the_date_line(self):
        lon, lat = np.arange(0.0, 360.0, 10.0), np.arange(-80.0, 81.0, 10.0)
        grid = SphericalAGrid2D.from_coords(lat=lat, lon=lon, R=6.371e6)
        wet = np.ones((lat.size, lon.size), dtype=bool)
        wet[14, 1] = False  # 60 N, 10 E
        # degrees, longitude first
        expected = great_circle_distance(
            10.0, 60.0, lon[None, :], lat[:, None], earth=sphere(6.371e6)
        )
        got = distance_to_coast(wet, grid)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-6)
        # 350 E is 20 degrees away, not 340
        assert got[14, 35] < 1.2e6

    def test_without_land_and_without_water(self):
        grid = CartesianAGrid2D.from_interior(3, 2, 3.0, 2.0)
        assert np.isinf(distance_to_coast(np.ones((2, 3), dtype=bool), grid)).all()
        assert not distance_to_coast(np.zeros((2, 3), dtype=bool), grid).any()

    def test_the_shape_must_be_the_grids(self):
        grid = CartesianAGrid2D.from_interior(3, 2, 3.0, 2.0)
        with pytest.raises(ValueError, match="shape"):
            distance_to_coast(np.ones((3, 2), dtype=bool), grid)
