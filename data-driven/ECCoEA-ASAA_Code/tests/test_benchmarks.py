import unittest
import warnings

import numpy as np

from eccoea_asaa.benchmarks import (
    configure_benchmarks,
    shifted_rotated_rastrigin,
    shifted_rotated_weierstrass,
)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.point = np.zeros((1, 20))

    def test_fixed_rotations_make_20d_objectives_stationary(self):
        np.random.seed(42)
        configure_benchmarks(rotation_mode="fixed")
        first_f8 = shifted_rotated_rastrigin(self.point)
        second_f8 = shifted_rotated_rastrigin(self.point)
        first_f9 = shifted_rotated_weierstrass(self.point)
        second_f9 = shifted_rotated_weierstrass(self.point)
        np.testing.assert_array_equal(first_f8, second_f8)
        np.testing.assert_array_equal(first_f9, second_f9)

    def test_legacy_mode_preserves_dynamic_20d_rotations(self):
        np.random.seed(42)
        configure_benchmarks(rotation_mode="legacy")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            first = shifted_rotated_rastrigin(self.point)
            second = shifted_rotated_rastrigin(self.point)
        self.assertFalse(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
