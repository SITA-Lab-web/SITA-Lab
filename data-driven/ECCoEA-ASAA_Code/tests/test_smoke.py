from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eccoea_asaa import ExperimentConfig, run_experiment


class SmokeTests(unittest.TestCase):
    def test_main_paper_smoke_profile(self):
        with TemporaryDirectory() as directory:
            result = run_experiment(
                ExperimentConfig(
                    function=1,
                    dimension=10,
                    distribution="iid",
                    output_dir=Path(directory),
                    profile="smoke",
                    verbose=False,
                )
            )
            self.assertEqual(len(result.best_fitness), 1)
            self.assertTrue(np.isfinite(result.best_fitness[0]))
            self.assertTrue(result.result_file.is_file())

    def test_supplementary_function_mapping(self):
        with TemporaryDirectory() as directory:
            result = run_experiment(
                ExperimentConfig(
                    function=11,
                    dimension=10,
                    distribution="iid",
                    suite="supplementary",
                    output_dir=Path(directory),
                    profile="smoke",
                    verbose=False,
                )
            )
            self.assertEqual(result.paper_function, 11)
            self.assertEqual(result.internal_function, 1)


if __name__ == "__main__":
    unittest.main()
