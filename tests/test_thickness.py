"""Wall lines, class map to thickness, and the network loader, all on drawn input."""
import importlib.util
import os
import unittest

import numpy as np

from fbce_flowviz import MM_PER_PX, ThicknessModel, fit_wall_lines, mean_on_common_columns, thickness_from_class_map
from fbce_flowviz.thickness import DEFAULT_WEIGHTS, weight_files

ROW = np.arange(164)[:, None]
X = np.arange(2040)
HAS_NETWORK = os.path.isfile(DEFAULT_WEIGHTS) and all(
    importlib.util.find_spec(m) for m in ("torch", "segmentation_models_pytorch"))


def bright_band(upper=30.0, lower=125.868, slope=0.002):
    """A frame without vapor: bright between two straight walls, dark outside."""
    inside = np.clip(ROW - (upper + slope * X) + 0.5, 0, 1) * np.clip(lower + slope * X - ROW + 0.5, 0, 1)
    return np.round(60 + 140 * inside).astype(np.uint8)


class WallLineTest(unittest.TestCase):
    def test_clear_walls_are_found(self):
        lines = fit_wall_lines(bright_band())
        self.assertTrue(lines.upper_fitted and lines.lower_accepted)
        self.assertLess(np.abs(lines.rows("upper") - (30 + 0.002 * X[:1950])).max(), 1.0)
        self.assertLess(np.abs(lines.rows("lower") - (125.868 + 0.002 * X[:1950])).max(), 1.0)

    def test_unclear_upper_wall_is_placed_from_the_lower_one(self):
        frame = bright_band(upper=20.0)                    # band too high for the channel
        lines = fit_wall_lines(frame)
        self.assertFalse(lines.upper_fitted)
        self.assertAlmostEqual(float((lines.rows("lower") - lines.rows("upper")).mean()), 95.868, delta=0.05)

    def test_wrong_size_is_refused(self):
        with self.assertRaises(ValueError):
            fit_wall_lines(np.zeros((100, 2040), np.uint8))


class ClassMapTest(unittest.TestCase):
    def setUp(self):
        self.lines = fit_wall_lines(bright_band(slope=0.0))
        self.top = int(np.ceil(self.lines.rows("upper")[0]))
        self.bottom = int(np.floor(self.lines.rows("lower")[0]))

    def test_layer_of_known_thickness(self):
        c = np.zeros((164, 1950), np.uint8)
        c[self.top:self.top + 20] = 1
        r = thickness_from_class_map(c, self.lines, "both")
        expected = (self.top + 19.5 - self.lines.rows("upper").mean()) * MM_PER_PX
        self.assertAlmostEqual(r.mean_mm["upper"], expected, places=6)
        self.assertEqual(r.mean_mm["lower"], 0.0)
        self.assertEqual(r.joined_share, 0.0)

    def test_gap_of_three_rows_is_bridged_and_of_four_is_not(self):
        c = np.zeros((164, 1950), np.uint8)
        c[self.top:self.top + 30] = 1
        c[self.top + 10:self.top + 13, :1000] = 0
        c[self.top + 10:self.top + 14, 1000:] = 0
        t = thickness_from_class_map(c, self.lines, "upper").thickness_mm["upper"] / MM_PER_PX
        self.assertAlmostEqual(t[0] - t[-1], 20.0, places=6)

    def test_detached_vapor_is_not_part_of_the_layer(self):
        c = np.zeros((164, 1950), np.uint8)
        c[self.top + 15:self.top + 30] = 1
        self.assertEqual(thickness_from_class_map(c, self.lines, "upper").mean_mm["upper"], 0.0)

    def test_joined_columns_have_no_thickness(self):
        c = np.zeros((164, 1950), np.uint8)
        c[self.top:self.top + 10] = 1
        c[self.top:self.bottom + 1, 500:695] = 1           # vapor from wall to wall
        c[self.top:self.bottom + 1, 700:705] = 2           # joined class
        r = thickness_from_class_map(c, self.lines, "both")
        self.assertAlmostEqual(r.joined_share, 200 / 1950)
        self.assertTrue(np.isnan(r.thickness_mm["upper"][500:695]).all())
        self.assertTrue(np.isfinite(r.thickness_mm["upper"][:500]).all())

    def test_common_columns(self):
        a, b = np.zeros((164, 1950), np.uint8), np.zeros((164, 1950), np.uint8)
        a[self.top:self.top + 10] = 1
        b[self.top:self.top + 20] = 1
        b[self.top:self.bottom + 1, 300:] = 2
        r = [thickness_from_class_map(m, self.lines, "upper") for m in (a, b)]
        means, columns = mean_on_common_columns(r, "upper")
        self.assertEqual(len(columns), 300)
        self.assertAlmostEqual((means[1] - means[0]) / MM_PER_PX, 10.0, places=6)
        b[self.top:self.bottom + 1, 100:] = 2
        with self.assertRaises(ValueError):
            mean_on_common_columns([r[0], thickness_from_class_map(b, self.lines, "upper")], "upper")


class NetworkTest(unittest.TestCase):
    def test_missing_weights_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            weight_files("no_such_file.pt")

    @unittest.skipUnless(HAS_NETWORK, "weights or torch not installed")
    def test_runs_on_cpu_and_averages_several_files(self):
        # the network was trained on real images, so only the form of the output is checked here
        reference = bright_band()
        frame = reference.copy()
        frame[30:60, 600:900] = 120
        one, two = ThicknessModel(device="cpu"), ThicknessModel([DEFAULT_WEIGHTS] * 2, device="cpu")
        r, s = one.measure(frame, reference, "both"), two.measure(frame, reference, "both")
        self.assertEqual(set(r.mean_mm), {"upper", "lower"})
        self.assertEqual(r.thickness_mm["upper"].shape, (1950,))
        self.assertTrue(0.0 <= r.joined_share <= 1.0)
        np.testing.assert_allclose(r.thickness_mm["upper"], s.thickness_mm["upper"])


if __name__ == "__main__":
    unittest.main()
