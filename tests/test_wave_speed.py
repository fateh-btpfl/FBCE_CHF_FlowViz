"""The wave speed measurement on short synthetic sequences of known speed."""
import os
import tempfile
import unittest

import numpy as np

from fbce_flowviz import MM_PER_PX, load_sequence, measure_wave_speed, synthetic_sequence
from fbce_flowviz.wave_speed import measure_space_time, space_time, time_blocks, to_m_per_s


class WaveSpeedTest(unittest.TestCase):
    def test_known_speed_is_recovered(self):
        s = synthetic_sequence("patches", speed=1.5, spacing=8.0, frames=150, seed=2)
        r = measure_wave_speed(s.frames, s.heated, s.reference, shuffle_test=False)
        self.assertTrue(r.accepted, r.tests)
        self.assertEqual(r.normalization, "reference")
        self.assertLess(abs(r.speed / s.true_speed - 1), 0.05)

    def test_pattern_that_does_not_travel_is_rejected(self):
        s = synthetic_sequence("patches", spacing=8.0, frames=100, pattern="standing", seed=4)
        self.assertEqual(s.true_speed, 0.0)
        self.assertFalse(measure_wave_speed(s.frames, s.heated, s.reference, shuffle_test=False).accepted)

    def test_all_tests_with_a_missing_frame_and_no_reference(self):
        s = synthetic_sequence("fronts", speed=1.0, spacing=8.0, frames=90, seed=1, reference=False)
        numbers = np.delete(np.arange(90), 45)
        r = measure_wave_speed(s.frames[numbers], s.heated, None, numbers)
        self.assertEqual(r.normalization, "temporal median")
        self.assertEqual(set(r.tests), {"travel", "half_spacing", "two_estimates", "along_the_flow", "frame_order"})
        self.assertLess(abs(r.speed / s.true_speed - 1), 0.10)

    def test_same_seed_gives_the_same_frames(self):
        a, b = (synthetic_sequence("packets", frames=5, seed=7, heated="both") for _ in range(2))
        self.assertTrue(np.array_equal(a.frames, b.frames))
        self.assertEqual(a.frames.shape, (5, 164, 2040))

    def test_speed_scales_with_frame_rate_only(self):
        s = synthetic_sequence("patches", speed=1.5, frames=60, seed=2)
        st = space_time(s.frames, s.heated, s.reference)
        a, b = (measure_space_time(st, frame_rate=f, shuffle_test=False) for f in (2000.0, 500.0))
        self.assertAlmostEqual(a.speed, 4 * b.speed)

    def test_units_and_blocks(self):
        self.assertAlmostEqual(to_m_per_s(10.0, 2000.0), 10 * MM_PER_PX * 1e-3 * 2000)
        self.assertEqual(time_blocks(np.arange(420)), [(0, 200), (200, 400)])            # 20 frames left over
        self.assertEqual(time_blocks(np.r_[0:100, 150:190]), [(0, 100), (100, 140)])     # a gap starts a new block

    def test_too_short_sequence(self):
        s = synthetic_sequence("patches", frames=10)
        with self.assertRaises(ValueError):
            measure_wave_speed(s.frames, s.heated, s.reference)

    def test_folder_is_read_in_order_of_frame_number(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            for k in (10, 9, 100):
                Image.fromarray(np.full((164, 2040), k, np.uint8)).save(os.path.join(d, f"camera_{k}.png"))
            frames, numbers = load_sequence(d)
        self.assertEqual(list(numbers), [9, 10, 100])
        self.assertEqual([int(f[0, 0]) for f in frames], [9, 10, 100])


if __name__ == "__main__":
    unittest.main()
