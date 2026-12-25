"""Closeness to CHF and the power law."""
import unittest

import numpy as np

from fbce_flowviz import closeness_from_conditions, closeness_from_frame, jakob_number, last_steady_heat_flux
from fbce_flowviz import correlation
from fbce_flowviz.closeness import DIFFERENCE, LOG_RATIO, coefficients, frame_statistics, refer_to_reference


class ClosenessTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.reference = rng.integers(150, 220, (164, 2040)).astype(np.uint8)
        self.frame = self.reference.copy()
        self.frame[30:70] //= 4                            # a dark layer

    def test_statistics(self):
        s = frame_statistics(np.full((164, 2040), 50, np.uint8))
        self.assertEqual((s["mean"], s["std"], s["dark_frac"], s["bright_frac"]), (50.0, 0.0, 1.0, 0.0))
        self.assertEqual((s["grad_mean"], s["entropy"]), (0.0, 0.0))
        self.assertEqual(set(s), set(LOG_RATIO + DIFFERENCE))
        self.assertEqual(len(s), 19)

    def test_reference_against_itself_is_zero(self):
        s = frame_statistics(self.reference)
        self.assertTrue(all(v == 0 for v in refer_to_reference(s, s).values()))

    def test_estimate(self):
        for inlet in ("subcooled", "saturated"):
            m = closeness_from_frame(self.frame, self.reference, inlet)
            self.assertTrue(np.isfinite(m) and m > 0)
            self.assertAlmostEqual(closeness_from_frame([self.frame] * 3, [self.reference], inlet), m)
        with self.assertRaises(ValueError):
            closeness_from_frame(self.frame, self.reference, "mixed")

    def test_coefficient_file(self):
        for inlet in ("subcooled", "saturated"):
            c = coefficients(inlet)["image_estimate"]
            self.assertEqual(tuple(c["statistics"]), LOG_RATIO + DIFFERENCE)
            self.assertTrue(len(c["mean"]) == len(c["scale"]) == len(c["coefficients"]) == 19)

    def test_conditions(self):
        q = last_steady_heat_flux(800.0, 130.0, True, subcooling=10.0)
        self.assertTrue(5 < q < 60)
        self.assertAlmostEqual(float(closeness_from_conditions(q, 800.0, 130.0, True, subcooling=10.0)), 1.0)
        with self.assertRaises(ValueError):
            last_steady_heat_flux(800.0, 130.0, True)


class CorrelationTest(unittest.TestCase):
    def test_against_the_rounded_law(self):
        for G, Ja, double in ((200, 0.05, False), (800, 0.13, True), (3200, 0.5, False)):
            law = 0.00977 * G ** 0.750 * (1 + Ja) ** -1.739 * (1.353 if double else 1.0)
            self.assertLess(abs(float(correlation.wave_speed(G, Ja, double)) / law - 1), 0.004)

    def test_arrays_and_range(self):
        c = correlation.wave_speed([800, 800], [0.1, 0.1], [True, False])
        self.assertAlmostEqual(c[0] / c[1], correlation.DOUBLE_SIDED_FACTOR)
        self.assertEqual(list(correlation.in_range([800, 100], [0.1, 0.1])), [True, False])
        self.assertAlmostEqual(float(jakob_number(1100.0, 10.0, 80000.0)), 0.1375)


if __name__ == "__main__":
    unittest.main()
