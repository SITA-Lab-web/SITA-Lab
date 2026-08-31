import unittest

from eccoea_asaa.algorithm import AdaboostModel
from eccoea_asaa.cli import build_parser
from eccoea_asaa.runner import ExperimentConfig


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.model = AdaboostModel.__new__(AdaboostModel)
        self.model.model_list = ["round-1", "round-2", "round-3"]
        self.model.model_weight = [0.8, 0.2, 0.5]

    def test_paper_aggregation_selects_median_indicator(self):
        selected_model, selected_weight = self.model._adaboost_ensemble()
        self.assertEqual(selected_model, "round-3")
        self.assertEqual(selected_weight, 0.5)

    def test_latest_selects_last_round(self):
        selected_model, selected_weight = self.model._adaboost_ensemble_2()
        self.assertEqual(selected_model, "round-3")
        self.assertEqual(selected_weight, 0.5)

    def test_latest_is_the_public_default(self):
        self.assertEqual(ExperimentConfig().round_aggregation, "latest")
        self.assertEqual(build_parser().parse_args([]).aggregation, "latest")


if __name__ == "__main__":
    unittest.main()
