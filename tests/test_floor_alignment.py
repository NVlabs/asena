"""Session calibration must level tilted floors without hiding real obstacles."""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from capra.nav.geometry.floor_alignment import (
    fit_floor_alignment,
    floor_elevation_bounds,
    floor_visibility,
)
from capra.nav.map.lidar_obstacles import LidarExtrinsic, lidar_to_body, rot_rpy


def scene(seed=0, *, roll=5.0, pitch=-12.0, height=1.23, rpy=None, clutter=True):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-4.5, 4.5, (5000, 2))
    floor = np.column_stack((xy, rng.normal(0.0, 0.006, len(xy))))
    # Broad table + wall + scattered returns compete with the floor plane.
    table = np.column_stack((rng.uniform(-1.5, 1.5, (1200, 2)),
                             rng.normal(0.7, 0.006, 1200)))
    wall = np.column_stack((np.full(1500, 3.0), rng.uniform(-4, 4, 1500),
                            rng.uniform(0.0, 2.0, 1500)))
    points = np.vstack((floor, table, wall)) if clutter else floor
    mount = rot_rpy(math.radians(roll), math.radians(pitch))
    level = rot_rpy(rpy[0], -rpy[1]) if rpy is not None else np.eye(3)
    raw = (points - [0.0, 0.0, height]) @ (level @ mount)
    return np.column_stack((raw, np.ones(len(raw))))


def samples(**kwargs):
    return [({"t": float(i + 1), "frame": "flu"}, scene(seed=i, **kwargs))
            for i in range(6)]


class FloorAlignmentTests(unittest.TestCase):
    def test_visibility_narrows_the_native_cone_with_a_margin(self):
        height, low, high = floor_visibility({"pitch_deg": 0.0, "tz": 1.23})
        self.assertEqual((height, low, high), (1.23, -51.0, 6.0))
        height, low, high = floor_visibility({"pitch_deg": 20.0, "tz": 1.23})
        self.assertAlmostEqual(low, -31.0)
        self.assertAlmostEqual(high, -14.0)

    def test_visibility_composes_body_and_mount_rotations(self):
        _, low, high = floor_visibility({"roll_deg": 10.0, "pitch_deg": 0.0},
                                         [math.radians(-10), 0.0])
        self.assertAlmostEqual(low, -51.0)
        self.assertAlmostEqual(high, 6.0)
        tilt = math.degrees(math.acos(math.cos(math.radians(15))
                                     * math.cos(math.radians(20))))
        _, low, high = floor_visibility({"roll_deg": 15.0, "pitch_deg": 20.0})
        self.assertAlmostEqual(low, -51.0 + tilt)
        self.assertAlmostEqual(high, 6.0 - tilt)

    def test_visibility_reports_an_empty_common_cone(self):
        _, low, high = floor_visibility({"pitch_deg": 35.0})
        self.assertGreaterEqual(low, high)

    def test_directional_cone_matches_rotated_sensor_rays(self):
        rotation = rot_rpy(math.radians(8), math.radians(20), math.radians(40))
        up = rotation[:, 2]
        bearing = np.linspace(-math.pi, math.pi, 49)
        lower, upper = floor_elevation_bounds(up, bearing)
        self.assertTrue(np.isfinite(lower).all())
        for boundary, expected in ((lower, -51.0), (upper, 6.0)):
            elevation = np.radians(boundary)
            rays = np.column_stack((np.cos(elevation) * np.cos(bearing),
                                     np.cos(elevation) * np.sin(bearing), np.sin(elevation)))
            sensor_elevation = np.degrees(np.arcsin(rays @ up))
            np.testing.assert_allclose(sensor_elevation, expected, atol=1e-9)

    def test_directional_cone_rotates_with_world_yaw(self):
        up = rot_rpy(0, math.radians(20))[:, 2]
        yaw = math.radians(70)
        spun = rot_rpy(0, 0, yaw) @ up
        bearing = np.linspace(-math.pi, math.pi, 31)
        a = floor_elevation_bounds(up, bearing)
        b = floor_elevation_bounds(spun, bearing + yaw)
        np.testing.assert_allclose(a, b, atol=1e-10)

    def test_degenerate_directional_cone_refuses_visibility(self):
        for axis in ([0, 0, 0], [float("nan"), 0, 1], [0, 0, -1], [1, 0, 0]):
            lower, upper = floor_elevation_bounds(axis, np.array([0.0, math.pi / 2]))
            self.assertTrue(np.isnan(lower).all())
            self.assertTrue(np.isnan(upper).all())

    def test_robust_tilt_and_height_recovery_with_clutter(self):
        result = fit_floor_alignment(samples())
        self.assertEqual(result["status"], "ok", result)
        self.assertAlmostEqual(result["values"]["roll_deg"], 5.0, delta=0.15)
        self.assertAlmostEqual(result["values"]["pitch_deg"], -12.0, delta=0.15)
        self.assertAlmostEqual(result["values"]["tz"], 1.23, delta=0.015)
        self.assertEqual(result["values"]["yaw_deg"], 0.0)
        self.assertGreater(result["fit"]["validation_sweeps"], 0)
        json.dumps(result, allow_nan=False)

    def test_combined_body_lean_is_removed_exactly(self):
        captures = []
        for i in range(6):
            rpy = [math.radians(8.0 + i * 0.1), math.radians(-7.0), 0.4]
            captures.append(({"t": float(i + 1), "frame": "flu", "rpy": rpy},
                             scene(i, roll=-9.0, pitch=10.0, rpy=rpy)))
        result = fit_floor_alignment(captures)
        self.assertEqual(result["status"], "ok", result)
        self.assertAlmostEqual(result["values"]["roll_deg"], -9.0, delta=0.15)
        self.assertAlmostEqual(result["values"]["pitch_deg"], 10.0, delta=0.15)
        corrected = lidar_to_body(captures[-1][1][:5000],
                                  LidarExtrinsic(**result["values"]), rpy)
        self.assertLess(float(np.sqrt(np.mean(corrected[:, 2] ** 2))), 0.015)

    def test_low_obstacle_keeps_its_actual_height(self):
        result = fit_floor_alignment(samples())
        self.assertEqual(result["status"], "ok", result)
        mount = rot_rpy(math.radians(5.0), math.radians(-12.0))
        raw = (np.array([[2.0, 0.3, 0.12], [2.0, 0.3, 0.0]]) - [0, 0, 1.23]) @ mount
        corrected = lidar_to_body(raw, LidarExtrinsic(**result["values"]))
        self.assertAlmostEqual(corrected[0, 2], 0.12, delta=0.012)
        self.assertAlmostEqual(corrected[1, 2], 0.0, delta=0.012)

    def test_large_but_supported_neck_tilt(self):
        result = fit_floor_alignment(samples(roll=8, pitch=-21))
        self.assertEqual(result["status"], "ok", result)
        self.assertAlmostEqual(result["values"]["pitch_deg"], -21, delta=0.2)

    def test_rejects_table_ceiling_wall_and_wrong_height(self):
        rng = np.random.default_rng(31)
        xy = rng.uniform(-4.0, 4.0, (3000, 2))
        bad_clouds = [np.column_stack((xy, np.full(3000, z)))
                      for z in (-0.65, 1.23, -2.0)]
        bad_clouds.append(np.column_stack((np.full(3000, 2.0), xy)))
        for points in bad_clouds:
            with self.subTest(z=float(np.mean(points[:, 2]))):
                result = fit_floor_alignment([({"t": i + 1, "frame": "flu"}, points)
                                              for i in range(6)])
                self.assertEqual(result["status"], "error", result)
                self.assertNotIn("values", result)

    def test_rejects_narrow_strip_and_small_floor_patch(self):
        rng = np.random.default_rng(42)
        for xy in (np.column_stack((rng.uniform(1, 5, 3000), rng.normal(0, .015, 3000))),
                   rng.uniform([1.5, 1.5], [2.0, 2.0], (3000, 2))):
            points = np.column_stack((xy, rng.normal(-1.23, .002, len(xy))))
            result = fit_floor_alignment([({"t": i + 1, "frame": "flu"}, points)
                                          for i in range(6)])
            self.assertEqual(result["status"], "error", result)

    def test_rejects_shift_on_held_out_sweep(self):
        captures = samples()
        captures[-1] = ({"t": 6.0, "frame": "flu"}, scene(6, pitch=-15.0))
        result = fit_floor_alignment(captures)
        self.assertEqual(result["status"], "error", result)

    def test_rejects_unsupported_tilt_and_noisy_floor(self):
        too_tilted = fit_floor_alignment(samples(pitch=-34))
        self.assertEqual(too_tilted["status"], "error", too_tilted)
        noisy = samples(clutter=False)
        rng = np.random.default_rng(102)
        for _, points in noisy:
            points[:, 2] += rng.normal(0, .065, len(points))
        result = fit_floor_alignment(noisy)
        self.assertEqual(result["status"], "error", result)

    def test_distinct_sweeps_and_consistent_attitude_metadata_required(self):
        captures = samples()
        for bad in (captures[:4], [captures[0]] * 6,
                    [({**m, "frame": "slam_raw"}, p) for m, p in captures],
                    [({**m, "rpy": [0.0, float("nan"), 0.0]}, p) for m, p in captures]):
            result = fit_floor_alignment(bad)
            self.assertEqual(result["status"], "error", result)
            json.dumps(result, allow_nan=False)
        captures[0][0]["rpy"] = [0.0, 0.0, 0.0]
        self.assertEqual(fit_floor_alignment(captures)["status"], "error")

    def test_malformed_or_degenerate_input_is_an_error(self):
        for pts in (np.empty((0, 4)), np.full((1000, 3), np.nan),
                    np.ones((1000, 2)), np.ones((1000, 3)), np.arange(20)):
            result = fit_floor_alignment([({"t": i + 1, "frame": "flu"}, pts)
                                          for i in range(6)])
            self.assertEqual(result["status"], "error", result)
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
