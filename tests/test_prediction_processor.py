"""
Unit tests for PredictionProcessor — softmax + label extraction from raw logits.
"""

import unittest

import torch

from core.prediction_processor import PredictionProcessor
from models.data_models import PredictionResult


class TestPredictionProcessor(unittest.TestCase):

    def setUp(self):
        self.processor = PredictionProcessor(class_names=["GOOD", "BAD"])

    # ── Basic functionality ──────────────────────────────────

    def test_returns_prediction_result(self):
        logits = torch.tensor([2.0, -1.0])
        result = self.processor.process(logits)
        self.assertIsInstance(result, PredictionResult)

    def test_correct_label_for_strong_class0(self):
        """High logit for index 0 → class 'GOOD'."""
        logits = torch.tensor([5.0, -5.0])
        result = self.processor.process(logits)
        self.assertEqual(result.label, "GOOD")

    def test_correct_label_for_strong_class1(self):
        """High logit for index 1 → class 'BAD'."""
        logits = torch.tensor([-5.0, 5.0])
        result = self.processor.process(logits)
        self.assertEqual(result.label, "BAD")

    def test_confidence_near_one_for_strong_logit(self):
        logits = torch.tensor([10.0, -10.0])
        result = self.processor.process(logits)
        self.assertGreater(result.confidence, 0.99)

    def test_confidence_near_half_for_equal_logits(self):
        logits = torch.tensor([0.0, 0.0])
        result = self.processor.process(logits)
        self.assertAlmostEqual(result.confidence, 0.5, places=2)

    # ── Probability dict ─────────────────────────────────────

    def test_probabilities_sum_to_one(self):
        logits = torch.tensor([1.5, 0.3])
        result = self.processor.process(logits)
        total = sum(result.probabilities.values())
        self.assertAlmostEqual(total, 1.0, places=3)

    def test_probabilities_has_correct_keys(self):
        logits = torch.tensor([1.0, 2.0])
        result = self.processor.process(logits)
        self.assertIn("GOOD", result.probabilities)
        self.assertIn("BAD", result.probabilities)

    def test_probabilities_are_rounded(self):
        logits = torch.tensor([1.0, 2.0])
        result = self.processor.process(logits)
        for v in result.probabilities.values():
            # Check 4 decimal places max
            self.assertEqual(v, round(v, 4))

    # ── Input shape handling ─────────────────────────────────

    def test_handles_2d_input(self):
        """Batch dimension (1, num_classes) should be squeezed."""
        logits = torch.tensor([[3.0, -1.0]])  # shape (1, 2)
        result = self.processor.process(logits)
        self.assertEqual(result.label, "GOOD")

    def test_handles_1d_input(self):
        logits = torch.tensor([3.0, -1.0])  # shape (2,)
        result = self.processor.process(logits)
        self.assertEqual(result.label, "GOOD")

    # ── Custom class names ───────────────────────────────────

    def test_custom_class_names(self):
        processor = PredictionProcessor(class_names=["CAT", "DOG"])
        logits = torch.tensor([-2.0, 3.0])
        result = processor.process(logits)
        self.assertEqual(result.label, "DOG")
        self.assertIn("CAT", result.probabilities)
        self.assertIn("DOG", result.probabilities)

    def test_default_class_names(self):
        processor = PredictionProcessor()
        self.assertEqual(processor.class_names, ["GOOD", "BAD"])


if __name__ == "__main__":
    unittest.main()
