"""
Unit tests for InspectionLogger — audit trail persistence and querying.
"""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from core.inspection_logger import InspectionLogger
from models.data_models import InspectionRecord, PredictionResult
from models.enums import InspectionResult
from storage.metadata_store import MetadataStore


class TestInspectionLogger(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "metadata.db"

        self.store = MetadataStore(self.db_path)
        self.logger_svc = InspectionLogger(metadata_store=self.store)

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self.store.save_product(
            product_id="p1", name="Test",
            created_at=now, updated_at=now,
        )
        self.store.save_model_info(
            model_id="m1", product_id="p1", version=1,
            status="READY", created_at=now,
        )

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def _make_prediction(self, label="GOOD", confidence=0.92):
        return PredictionResult(
            label=label, confidence=confidence,
            probabilities={"GOOD": confidence, "BAD": 1 - confidence},
        )

    def _make_record(self, decision=InspectionResult.PASS):
        return InspectionRecord(
            inspection_id="insp-001",
            product_id="p1",
            model_id="m1",
            prediction=self._make_prediction(),
            decision=decision,
        )

    # ── Log inspection ───────────────────────────────────────

    def test_log_inspection_persists(self):
        record = self._make_record()
        self.logger_svc.log_inspection(record)

        history = self.logger_svc.get_inspections(product_id="p1")
        self.assertEqual(len(history), 1)

    def test_log_inspection_stores_prediction_data(self):
        record = self._make_record()
        self.logger_svc.log_inspection(record)

        history = self.logger_svc.get_inspections(product_id="p1")
        pred = history[0]["prediction"]
        self.assertEqual(pred["label"], "GOOD")
        self.assertAlmostEqual(pred["confidence"], 0.92, places=2)

    def test_log_inspection_stores_decision(self):
        record = self._make_record(decision=InspectionResult.REJECT)
        self.logger_svc.log_inspection(record)

        history = self.logger_svc.get_inspections(product_id="p1")
        self.assertEqual(history[0]["decision"], "REJECT")

    # ── create_and_log ───────────────────────────────────────

    def test_create_and_log_returns_record(self):
        pred = self._make_prediction()
        record = self.logger_svc.create_and_log(
            product_id="p1", model_id="m1",
            prediction=pred, decision=InspectionResult.PASS,
        )
        self.assertIsInstance(record, InspectionRecord)
        self.assertIsNotNone(record.inspection_id)

    def test_create_and_log_persists(self):
        pred = self._make_prediction()
        self.logger_svc.create_and_log(
            product_id="p1", model_id="m1",
            prediction=pred, decision=InspectionResult.PASS,
        )
        history = self.logger_svc.get_inspections(product_id="p1")
        self.assertEqual(len(history), 1)

    # ── Query inspections ────────────────────────────────────

    def test_query_respects_limit(self):
        for i in range(10):
            record = InspectionRecord(
                inspection_id=f"insp-{i:03d}",
                product_id="p1", model_id="m1",
                prediction=self._make_prediction(),
                decision=InspectionResult.PASS,
            )
            self.logger_svc.log_inspection(record)

        results = self.logger_svc.get_inspections(product_id="p1", limit=5)
        self.assertEqual(len(results), 5)

    def test_query_empty_product(self):
        results = self.logger_svc.get_inspections(product_id="nonexistent")
        self.assertEqual(len(results), 0)

    # ── Summary ──────────────────────────────────────────────

    def test_summary_counts(self):
        # Log 3 PASS and 2 REJECT
        for i in range(3):
            self.logger_svc.create_and_log(
                product_id="p1", model_id="m1",
                prediction=self._make_prediction(),
                decision=InspectionResult.PASS,
            )
        for i in range(2):
            self.logger_svc.create_and_log(
                product_id="p1", model_id="m1",
                prediction=self._make_prediction(label="BAD", confidence=0.95),
                decision=InspectionResult.REJECT,
            )

        summary = self.logger_svc.get_summary("p1")
        self.assertEqual(summary["total"], 5)
        self.assertEqual(summary["pass"], 3)
        self.assertEqual(summary["reject"], 2)
        self.assertAlmostEqual(summary["pass_rate"], 0.6, places=2)

    def test_summary_empty_product(self):
        summary = self.logger_svc.get_summary("p1")
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["pass_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
