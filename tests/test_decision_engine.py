"""
Unit tests for DecisionEngine — threshold-based pass/reject/review logic.
"""

import unittest

from core.decision_engine import DecisionEngine
from models.data_models import PredictionResult
from models.enums import InspectionResult


class TestDecisionEngine(unittest.TestCase):

    def setUp(self):
        self.engine = DecisionEngine(pass_threshold=0.85, reject_threshold=0.85)

    # ── Core decision logic ──────────────────────────────────

    def test_high_good_confidence_passes(self):
        """GOOD prob >= pass_threshold → PASS."""
        pred = PredictionResult(
            label="GOOD", confidence=0.92,
            probabilities={"GOOD": 0.92, "BAD": 0.08}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.PASS)

    def test_high_bad_confidence_rejects(self):
        """BAD prob >= reject_threshold → REJECT."""
        pred = PredictionResult(
            label="BAD", confidence=0.95,
            probabilities={"GOOD": 0.05, "BAD": 0.95}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REJECT)

    def test_uncertain_prediction_goes_to_review(self):
        """Neither threshold met → REVIEW."""
        pred = PredictionResult(
            label="BAD", confidence=0.60,
            probabilities={"GOOD": 0.40, "BAD": 0.60}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REVIEW)

    def test_exact_threshold_passes(self):
        """GOOD prob == pass_threshold → PASS (boundary test)."""
        pred = PredictionResult(
            label="GOOD", confidence=0.85,
            probabilities={"GOOD": 0.85, "BAD": 0.15}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.PASS)

    def test_exact_reject_threshold_rejects(self):
        """BAD prob == reject_threshold → REJECT (boundary test)."""
        pred = PredictionResult(
            label="BAD", confidence=0.85,
            probabilities={"GOOD": 0.15, "BAD": 0.85}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REJECT)

    def test_just_below_both_thresholds_reviews(self):
        """Both probs just below thresholds → REVIEW."""
        pred = PredictionResult(
            label="GOOD", confidence=0.84,
            probabilities={"GOOD": 0.84, "BAD": 0.16}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REVIEW)

    # ── Threshold updates ────────────────────────────────────

    def test_update_pass_threshold(self):
        self.engine.update_thresholds(pass_threshold=0.50)
        self.assertEqual(self.engine.pass_threshold, 0.50)

    def test_update_reject_threshold(self):
        self.engine.update_thresholds(reject_threshold=0.90)
        self.assertEqual(self.engine.reject_threshold, 0.90)

    def test_update_both_thresholds(self):
        self.engine.update_thresholds(pass_threshold=0.70, reject_threshold=0.70)
        self.assertEqual(self.engine.pass_threshold, 0.70)
        self.assertEqual(self.engine.reject_threshold, 0.70)

    def test_invalid_pass_threshold_raises(self):
        with self.assertRaises(ValueError):
            self.engine.update_thresholds(pass_threshold=1.5)

    def test_invalid_reject_threshold_raises(self):
        with self.assertRaises(ValueError):
            self.engine.update_thresholds(reject_threshold=-0.1)

    def test_lowered_threshold_changes_decision(self):
        """After lowering threshold, borderline case now passes."""
        pred = PredictionResult(
            label="GOOD", confidence=0.60,
            probabilities={"GOOD": 0.60, "BAD": 0.40}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REVIEW)

        self.engine.update_thresholds(pass_threshold=0.50)
        self.assertEqual(self.engine.decide(pred), InspectionResult.PASS)

    # ── Properties ───────────────────────────────────────────

    def test_review_zone_description(self):
        desc = self.engine.review_zone
        self.assertIn("85%", desc)
        self.assertIn("REVIEW", desc)

    # ── Missing probability keys ─────────────────────────────

    def test_missing_good_key_defaults_to_zero(self):
        """If 'GOOD' key missing, treated as 0.0 → won't pass."""
        pred = PredictionResult(
            label="BAD", confidence=0.90,
            probabilities={"BAD": 0.90}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.REJECT)

    def test_missing_bad_key_defaults_to_zero(self):
        """If 'BAD' key missing, treated as 0.0 → won't reject."""
        pred = PredictionResult(
            label="GOOD", confidence=0.90,
            probabilities={"GOOD": 0.90}
        )
        self.assertEqual(self.engine.decide(pred), InspectionResult.PASS)


if __name__ == "__main__":
    unittest.main()
