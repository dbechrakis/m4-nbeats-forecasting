import unittest

import numpy as np

from deepforecast.intervals import around, conformal_width, coverage, msis, naive_interval


class IntervalTests(unittest.TestCase):
    def test_msis_matches_a_hand_calculation(self):
        actual = np.array([[5.0, 12.0, 1.0]])
        low, high = np.array([[4.0, 4.0, 4.0]]), np.array([[10.0, 10.0, 10.0]])
        # width 6 each; 12 is 2 above and 1 is 3 below, each costs 2 / 0.05 = 40 per unit
        self.assertAlmostEqual(msis(actual, low, high, np.array([2.0]))[0], (18 + 80 + 120) / 3 / 2)
        self.assertAlmostEqual(coverage(actual, low, high)[0], 1 / 3)

    def test_the_width_is_the_corrected_quantile_for_each_step(self):
        errors = np.column_stack([np.arange(1.0, 100.0), 10 * np.arange(1.0, 100.0)])
        width = conformal_width(errors * 2, np.zeros_like(errors), np.full(99, 2.0))
        np.testing.assert_allclose(width, [95.0, 950.0])
        flat = conformal_width(np.vstack([errors * 2, [[7, 7]]]), np.zeros((100, 2)), np.append(np.full(99, 2.0), 0.0))
        np.testing.assert_allclose(flat, width)
        with self.assertRaises(ValueError):
            conformal_width(errors[:10], np.zeros((10, 2)), np.ones(10))

    def test_intervals_cover_the_nominal_share_when_errors_keep_their_distribution(self):
        rng = np.random.default_rng(0)
        scale = rng.uniform(1, 50, 1000)
        noise = rng.standard_t(4, (2, 1000, 5)) * scale[:, None] * np.arange(1, 6)
        width = conformal_width(noise[0], np.zeros((1000, 5)), scale)
        centre = np.full((1000, 5), 1e6)
        inside = coverage(centre + noise[1], *around(centre, width, scale))
        self.assertAlmostEqual(inside.mean(), 0.95, delta=0.015)

    def test_the_lower_limit_is_never_negative(self):
        low, high = around(np.array([[1.0]]), np.array([5.0]), np.array([1.0]))
        self.assertEqual((low[0, 0], high[0, 0]), (0.0, 6.0))

    def test_the_naive_interval_widens_with_the_root_of_the_step(self):
        low, high = naive_interval([np.array([1.0, 2.0, 1.0, 2.0])], 4)
        np.testing.assert_allclose((high - low)[0] / (high - low)[0, 0], [1, np.sqrt(2), np.sqrt(3), 2])
        np.testing.assert_allclose((high + low) / 2, np.full((1, 4), 2.0))


if __name__ == "__main__":
    unittest.main()
