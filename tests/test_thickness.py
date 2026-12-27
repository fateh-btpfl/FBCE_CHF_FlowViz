"""Wall lines, class map to thickness, and the network loader, all on drawn input."""
import importlib.util
import os
import unittest

import numpy as np

from fbce_flowviz import MM_PER_PX, ThicknessModel, fit_wall_lines, mean_on_common_columns, thickness_from_class_map
from fbce_flowviz.images import WallLines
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
        r = [thickness_from_class_map(m, self.lines, "both") for m in (a, b)]
        means, columns = mean_on_common_columns(r, "upper")
        self.assertEqual(len(columns), 300)
        self.assertAlmostEqual((means[1] - means[0]) / MM_PER_PX, 10.0, places=6)
        b[self.top:self.bottom + 1, 100:] = 2
        with self.assertRaises(ValueError):
            mean_on_common_columns([r[0], thickness_from_class_map(b, self.lines, "both")], "upper")
        # one heated wall: nothing is joined, so all columns are common
        r = [thickness_from_class_map(m, self.lines, "upper") for m in (a, b)]
        means, columns = mean_on_common_columns(r, "upper")
        self.assertEqual(len(columns), 1950)
        np.testing.assert_allclose(means, [q.mean_mm["upper"] for q in r])


class OneHeatedWallTest(unittest.TestCase):
    """Walls at rows 30.7 and 126.3, 95.6 px apart. Turning the rows r into 157 - r swaps the walls."""

    def setUp(self):
        self.lines = WallLines((0.0, 30.7), (0.0, 126.3), True, True, 95.6)
        self.lit = np.zeros(1950, bool)
        self.lit[50:1900] = True

    def for_each_wall(self, c):
        """The class map read with the upper wall heated, and its mirror image with the lower wall heated."""
        mirror = np.zeros_like(c)
        mirror[:158] = c[157::-1]
        return [(wall, m, thickness_from_class_map(m, self.lines, wall, self.lit))
                for wall, m in (("upper", c), ("lower", mirror))]

    def layer(self):
        """20 rows of vapor; 90 rows, 5.8 px from the other wall, over 300 columns; wall to wall over 300 more."""
        c = np.zeros((164, 1950), np.uint8)
        c[31:51] = 1
        c[31:121, 600:900] = 1
        c[31:127, 900:1200] = 1
        return c

    def test_thickest_columns_enter_the_mean(self):
        for wall, m, r in self.for_each_wall(self.layer()):
            t = r.thickness_mm[wall] / MM_PER_PX
            np.testing.assert_allclose(t[50:600], 19.8)
            np.testing.assert_allclose(t[600:900], 89.8)
            np.testing.assert_allclose(t[1200:1900], 19.8)
            np.testing.assert_array_equal(np.isfinite(t), self.lit)
            expected = (1250 * 19.8 + 300 * 89.8 + 300 * 95.6) / 1850        # px, 1850 illuminated columns
            self.assertAlmostEqual(r.mean_mm[wall] / MM_PER_PX, expected, places=9)
            self.assertFalse(r.joined.any())
            self.assertEqual(r.joined_share, 0.0)
            # the same frame with both walls heated has no thickness in the 600 thickest columns
            both = thickness_from_class_map(m, self.lines, "both", self.lit)
            self.assertTrue(np.isnan(both.thickness_mm[wall][600:1200]).all())
            self.assertAlmostEqual(both.mean_mm[wall] / MM_PER_PX, 19.8, places=9)

    def test_thickness_stops_at_the_other_wall(self):
        for wall, m, r in self.for_each_wall(self.layer()):
            to_edge = np.abs(r.edge_px[wall] - self.lines.rows(wall))[900:1200]
            np.testing.assert_allclose(to_edge, 95.8)                        # 0.2 px past the other wall line
            np.testing.assert_allclose(r.thickness_mm[wall][900:1200] / MM_PER_PX, 95.6)

    def test_joined_pixel_without_vapor_at_the_heated_wall_gives_zero(self):
        c = self.layer()
        c[:, 200:400] = 0
        c[60:71, 200:300] = 2                                                # detached
        c[60:127, 300:400] = 2                                               # attached to the unheated wall
        for wall, m, r in self.for_each_wall(c):
            np.testing.assert_array_equal(r.thickness_mm[wall][200:400], 0.0)
            expected = (1050 * 19.8 + 300 * 89.8 + 300 * 95.6) / 1850
            self.assertAlmostEqual(r.mean_mm[wall] / MM_PER_PX, expected, places=9)

    def test_joined_class_attached_to_the_heated_wall_is_part_of_the_layer(self):
        c = self.layer()
        c[31:51, 200:400] = 2
        for wall, m, r in self.for_each_wall(c):
            np.testing.assert_allclose(r.thickness_mm[wall][200:400] / MM_PER_PX, 19.8)

    def test_both_walls_heated_is_unchanged(self):
        c = self.layer()
        c[110:127, 1000:] = 1
        c[60:71, 300:400] = 2
        r = thickness_from_class_map(c, self.lines, "both", self.lit)
        # values read before the rule for one heated wall was changed
        self.assertAlmostEqual(r.mean_mm["upper"], 1.03266992114157, places=12)
        self.assertAlmostEqual(r.mean_mm["lower"], 0.5333420409584917, places=12)
        self.assertAlmostEqual(r.joined_share, 0.3783783783783784, places=12)
        joined = np.zeros(1950, bool)
        joined[300:400] = joined[600:1200] = True
        np.testing.assert_array_equal(r.joined, joined)
        for wall in ("upper", "lower"):
            np.testing.assert_array_equal(np.isfinite(r.thickness_mm[wall]), self.lit & ~joined)


class NetworkTest(unittest.TestCase):
    def test_missing_weights_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            weight_files("no_such_file.pt")

    def test_weight_files_agree_with_the_manifest(self):
        import json
        from fbce_flowviz.thickness import MODEL_DIR
        with open(os.path.join(MODEL_DIR, "weights_manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        listed = {e["file"]: e["bytes"] for e in manifest["files"]}
        self.assertEqual(sorted(manifest["in_this_repository"]), sorted(listed))
        present = [os.path.basename(p) for p in weight_files(MODEL_DIR)]
        self.assertEqual(present, sorted(listed))        # the folder holds the 13 networks and nothing else
        for name, size in listed.items():
            self.assertEqual(os.path.getsize(os.path.join(MODEL_DIR, name)), size)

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
