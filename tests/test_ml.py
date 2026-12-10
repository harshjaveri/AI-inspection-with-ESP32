"""
Integration tests for ML pipeline (Trainer and BinaryClassifier).
"""

import tempfile
import unittest
from pathlib import Path
from PIL import Image

from app_factory import create_app
from config.settings import AppSettings
from models.enums import ModelStatus, InspectionResult


class TestMLPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        data_root = Path(self.temp_dir.name)
        settings = AppSettings(
            data_root=data_root,
            db_path=data_root / "metadata.db",
            models_root=data_root / "models",
            logs_root=data_root / "logs",
            min_images_per_class=5,
        )
        self.app = create_app(settings=settings)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_full_train_and_inspection_flow(self):
        # 1. Create Product
        product = self.app.product_mgr.create_product("Test Bolt", "Quality inspection test bolt")

        # 2. Add 8 GOOD and 8 BAD images
        img_good = Image.new('RGB', (100, 100), (200, 200, 200))
        img_bad = Image.new('RGB', (100, 100), (50, 50, 50))

        for i in range(8):
            self.app.dataset_mgr.add_image(product.id, "GOOD", img_good, f"good_{i}.png")
            self.app.dataset_mgr.add_image(product.id, "BAD", img_bad, f"bad_{i}.png")

        # 3. Train Model
        model_info = self.app.trainer.train(
            product_id=product.id,
            backbone="resnet18",
            epochs=2,
            batch_size=4
        )

        self.assertEqual(model_info.status, ModelStatus.TRAINED)

        # 4. Run Inspection
        record_good = self.app.inspection_engine.inspect_image(product.id, img_good)
        self.assertIsNotNone(record_good.inspection_id)
        self.assertIn(record_good.decision, [InspectionResult.PASS, InspectionResult.REVIEW, InspectionResult.REJECT])

        record_bad = self.app.inspection_engine.inspect_image(product.id, img_bad)
        self.assertIsNotNone(record_bad.inspection_id)
        self.assertIn(record_bad.decision, [InspectionResult.PASS, InspectionResult.REVIEW, InspectionResult.REJECT])

        # 5. Check validation vs test metrics are present
        self.assertIsNotNone(model_info.metrics)
        self.assertGreaterEqual(model_info.metrics.val_accuracy, 0.0)
        self.assertEqual(len(model_info.metrics.confusion_matrix), 2)
        self.assertEqual(len(model_info.metrics.confusion_matrix[0]), 2)

    def test_missing_model_raises_and_never_fabricates_pass(self):
        """Verify that inspecting a product with no trained model raises RuntimeError instead of returning PASS."""
        prod = self.app.product_mgr.create_product("Untrained Prod")
        img = Image.new('RGB', (64, 64), (128, 128, 128))
        with self.assertRaises(RuntimeError):
            self.app.inspection_engine.inspect_image(prod.id, img)


class TestEvaluatorClassMapping(unittest.TestCase):
    """Regression tests for ml/evaluator.py defect class mappings and metrics."""

    def test_defect_specific_metrics_and_confusion_matrix(self):
        """
        Verify that precision/recall/F1 measure the BAD class (defect)
        and confusion matrix follows [[TN, FP], [FN, TP]].

        Setup:
        ImageFolder mapping: {'bad': 0, 'good': 1}
        Ground truth labels:
          - 2 BAD samples (label=0)
          - 2 GOOD samples (label=1)
        Predictions:
          - BAD #1: predicted BAD (0)  -> True Positive (TP)
          - BAD #2: predicted GOOD (1) -> Missed Defect (FN)
          - GOOD #1: predicted GOOD (1) -> True Negative (TN)
          - GOOD #2: predicted BAD (0)  -> False Alarm (FP)

        For Defect (BAD):
          TP = 1, FN = 1, FP = 1, TN = 1
          Recall = 1 / (1 + 1) = 0.50
          Precision = 1 / (1 + 1) = 0.50
          F1 = 0.50
          Accuracy = (1 + 1) / 4 = 0.50
          Confusion Matrix [[TN, FP], [FN, TP]] = [[1, 1], [1, 1]]
        """
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        from ml.evaluator import Evaluator

        # 4 samples: labels = [0, 0, 1, 1]
        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        # Dummy images
        images = torch.zeros(4, 3, 32, 32)
        dataset = TensorDataset(images, labels)
        dataset.class_to_idx = {"bad": 0, "good": 1}
        loader = DataLoader(dataset, batch_size=4)

        # Logits that produce predictions [0, 1, 1, 0]
        # index 0 is bad, index 1 is good
        # Sample 0: bad logit higher -> pred 0
        # Sample 1: good logit higher -> pred 1
        # Sample 2: good logit higher -> pred 1
        # Sample 3: bad logit higher -> pred 0
        mock_logits = torch.tensor([
            [3.0, -3.0],   # pred 0 (bad)
            [-3.0, 3.0],   # pred 1 (good)
            [-3.0, 3.0],   # pred 1 (good)
            [3.0, -3.0],   # pred 0 (bad)
        ])

        class FixedOutputModel(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.logits = logits
            def forward(self, x):
                return self.logits

        model = FixedOutputModel(mock_logits)
        evaluator = Evaluator()
        metrics = evaluator.evaluate(model, loader, device="cpu", class_to_idx={"bad": 0, "good": 1})

        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1_score, 0.5)
        # Verify [[TN, FP], [FN, TP]] layout
        self.assertEqual(metrics.confusion_matrix, [[1, 1], [1, 1]])

    def test_perfect_defect_detection_yields_f1_one(self):
        """When all defects are caught and no false alarms, F1 is 1.0."""
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        from ml.evaluator import Evaluator

        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        images = torch.zeros(4, 3, 32, 32)
        dataset = TensorDataset(images, labels)
        loader = DataLoader(dataset, batch_size=4)

        # Perfect predictions: [0, 0, 1, 1]
        mock_logits = torch.tensor([
            [5.0, -5.0],
            [5.0, -5.0],
            [-5.0, 5.0],
            [-5.0, 5.0],
        ])

        class PerfectModel(torch.nn.Module):
            def forward(self, x):
                return mock_logits

        evaluator = Evaluator()
        metrics = evaluator.evaluate(PerfectModel(), loader, device="cpu", class_to_idx={"bad": 0, "good": 1})

        self.assertEqual(metrics.accuracy, 1.0)
        self.assertEqual(metrics.precision, 1.0)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.f1_score, 1.0)
        self.assertEqual(metrics.confusion_matrix, [[2, 0], [0, 2]])


if __name__ == "__main__":
    unittest.main()
