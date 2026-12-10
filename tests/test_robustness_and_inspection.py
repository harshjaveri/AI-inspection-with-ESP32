"""
Unit tests for inspection robustness, safety, error handling, and product model selection.
"""

import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
import torch

from app_factory import create_app
from config.settings import AppSettings
from models.data_models import PredictionResult
from ml.classifier import BinaryClassifier
from models.data_models import DatasetInfo, PredictionResult, TrainingConfig, TrainingMetrics
from models.enums import InspectionResult, ModelStatus


class TestRobustnessAndInspection(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.settings = AppSettings(
            data_root=self.root,
            db_path=self.root / "metadata.db",
            models_root=self.root / "models",
            logs_root=self.root / "logs",
            min_images_per_class=3,
        )
        self.app = create_app(self.settings)

        # Create two products
        self.prod_a = self.app.product_mgr.create_product("Product Alpha")
        self.prod_b = self.app.product_mgr.create_product("Product Beta")

        # Register a model for Product Alpha directly
        classifier = BinaryClassifier(backbone="resnet18", num_classes=2, pretrained=False)
        self.model_a = self.app.model_registry.register_model(
            product_id=self.prod_a.id,
            model_state=classifier.state_dict(),
            config=TrainingConfig(backbone="resnet18", threshold=0.85),
            metrics=TrainingMetrics(accuracy=1.0, precision=1.0, recall=1.0, f1_score=1.0, confusion_matrix=[[5, 0], [0, 5]]),
            dataset_snapshot=DatasetInfo(product_id=self.prod_a.id, good_count=5, bad_count=5, total_count=10),
            model_type="classifier",
        )

    def tearDown(self):
        import logging
        root_logger = logging.getLogger("inspection_platform")
        for h in root_logger.handlers:
            try:
                h.close()
            except Exception:
                pass
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    # ── Missing and Corrupted Models ─────────────────────────

    def test_missing_model_raises_runtime_error(self):
        """Inspection on Product Beta (which has no trained models) must raise RuntimeError."""
        img = Image.new("RGB", (64, 64), (100, 100, 100))
        with self.assertRaises(RuntimeError) as ctx:
            self.app.inspection_engine.inspect_image(self.prod_b.id, img)
        self.assertIn("No trained model found", str(ctx.exception))

    def test_corrupted_model_file_raises_error(self):
        """If model checkpoint file is corrupted with garbage bytes, it should raise RuntimeError."""
        corrupt_path = self.model_a.model_path
        self.assertTrue(corrupt_path.exists())
        # Overwrite with corrupt bytes
        with open(corrupt_path, "wb") as f:
            f.write(b"NOT_A_VALID_PYTORCH_CHECKPOINT_GARBAGE_BYTES")

        img = Image.new("RGB", (64, 64), (100, 100, 100))
        # Unload any cached model first
        self.app.inference_engine.unload_model()

        with self.assertRaises(RuntimeError) as ctx:
            self.app.inspection_engine.inspect_image(self.prod_a.id, img, model_id=self.model_a.model_id)
        self.assertIn("corrupted or incompatible", str(ctx.exception))

    def test_incompatible_product_model_raises_value_error(self):
        """Attempting to inspect Product Beta with Product Alpha's model must raise ValueError."""
        img = Image.new("RGB", (64, 64), (100, 100, 100))
        with self.assertRaises(ValueError) as ctx:
            self.app.inspection_engine.inspect_image(
                product_id=self.prod_b.id,
                image=img,
                model_id=self.model_a.model_id,
            )
        self.assertIn("belongs to product", str(ctx.exception))

    # ── Invalid Images and Inference Failures ────────────────

    def test_nonexistent_image_path_raises_file_not_found(self):
        bad_path = self.root / "does_not_exist.png"
        with self.assertRaises(FileNotFoundError):
            self.app.inspection_engine.inspect_image(self.prod_a.id, bad_path)

    def test_corrupt_image_file_raises_value_error(self):
        corrupt_img = self.root / "corrupt_image.png"
        with open(corrupt_img, "wb") as f:
            f.write(b"NOT_AN_IMAGE_FILE_DATA")

        with self.assertRaises(ValueError) as ctx:
            self.app.inspection_engine.inspect_image(self.prod_a.id, corrupt_img)
        self.assertIn("Failed to read image", str(ctx.exception))

    def test_empty_numpy_array_raises_value_error(self):
        empty_arr = np.array([])
        with self.assertRaises(ValueError):
            self.app.inspection_engine.inspect_image(self.prod_a.id, empty_arr)

    def test_invalid_type_raises_type_error(self):
        with self.assertRaises(TypeError):
            self.app.inspection_engine.inspect_image(self.prod_a.id, 12345)

    # ── Uncertain Predictions Returning REVIEW ───────────────

    def test_uncertain_prediction_returns_review(self):
        """When defect probability falls in the uncertain zone, verdict must be REVIEW."""
        pred = PredictionResult(
            label="GOOD",
            confidence=0.55,
            probabilities={"GOOD": 0.55, "BAD": 0.45},
        )
        # Default pass_threshold=0.85, reject_threshold=0.85
        verdict = self.app.decision_engine.decide(pred)
        self.assertEqual(verdict, InspectionResult.REVIEW)

    # ── Dataset Capture and Correct Image Labeling ───────────

    def test_dataset_capture_and_labeling(self):
        """Verify adding images through DatasetManager puts them in correct directories and counts."""
        img = Image.new("RGB", (64, 64), (50, 150, 250))
        saved_good = self.app.dataset_mgr.add_image(self.prod_b.id, "good", img, "good_snap.png")
        saved_bad = self.app.dataset_mgr.add_image(self.prod_b.id, "bad", img, "bad_snap.png")

        self.assertTrue(saved_good.exists())
        self.assertTrue(saved_bad.exists())
        self.assertIn("good", str(saved_good))
        self.assertIn("bad", str(saved_bad))

        summary = self.app.dataset_mgr.get_dataset_summary(self.prod_b.id)
        self.assertEqual(summary.good_count, 1)
        self.assertEqual(summary.bad_count, 1)


if __name__ == "__main__":
    unittest.main()
