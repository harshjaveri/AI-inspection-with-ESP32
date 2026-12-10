"""
Unit and integration tests for PatchAnomalyDetector (small-data anomaly detection).
"""

import tempfile
import time
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import torch

from app_factory import create_app
from config.settings import AppSettings
from ml.anomaly_detector import PatchAnomalyDetector
from models.enums import InspectionResult, ModelStatus


class TestAnomalyDetector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        # Create dummy good images (smooth gray circles)
        self.good_images: list[Path] = []
        for i in range(5):
            img = Image.new("RGB", (128, 128), color=(220, 220, 220))
            draw = ImageDraw.Draw(img)
            draw.ellipse((30, 30, 98, 98), fill=(100, 100, 100), outline=(50, 50, 50), width=2)
            p = self.root / f"good_{i}.png"
            img.save(p)
            self.good_images.append(p)

        # Create a defective image (circle with a bright red scratch)
        self.bad_img = Image.new("RGB", (128, 128), color=(220, 220, 220))
        draw_bad = ImageDraw.Draw(self.bad_img)
        draw_bad.ellipse((30, 30, 98, 98), fill=(100, 100, 100), outline=(50, 50, 50), width=2)
        draw_bad.line((40, 40, 85, 85), fill=(255, 0, 0), width=4)
        self.bad_path = self.root / "bad_defect.png"
        self.bad_img.save(self.bad_path)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_fit_and_predict_anomaly(self):
        detector = PatchAnomalyDetector(backbone_name="resnet18", image_size=128, device="cpu", reduced_dim=32)

        t0 = time.time()
        stats = detector.fit(self.good_images)
        train_time = time.time() - t0

        self.assertTrue(detector.is_fitted)
        self.assertGreater(train_time, 0.0)
        self.assertEqual(stats["num_samples"], 5)

        # Predict on a normal GOOD image
        with Image.open(self.good_images[0]) as good_pil:
            t_inf0 = time.time()
            good_res = detector.predict_image(good_pil)
            inf_time_ms = (time.time() - t_inf0) * 1000

        self.assertIsNotNone(good_res.anomaly_score)
        self.assertGreater(inf_time_ms, 0.0)

        # Predict on defective image
        bad_res = detector.predict_image(self.bad_img)
        self.assertIsNotNone(bad_res.anomaly_score)

        # Defective image should have a higher anomaly score than clean good image
        self.assertGreater(bad_res.anomaly_score, good_res.anomaly_score)

        # Verify spatial anomaly heatmap is generated
        heatmap = detector.generate_heatmap(self.bad_img)
        self.assertIsNotNone(heatmap)
        self.assertEqual(heatmap.shape, (128, 128))
        self.assertGreaterEqual(float(heatmap.max()), float(heatmap.min()))

    def test_save_and_load_checkpoint(self):
        detector = PatchAnomalyDetector(backbone_name="resnet18", image_size=128, device="cpu", reduced_dim=32)
        detector.fit(self.good_images)

        ckpt_path = self.root / "detector.pt"
        detector.save(ckpt_path)
        self.assertTrue(ckpt_path.exists())

        loaded = PatchAnomalyDetector.from_checkpoint(ckpt_path, device="cpu")
        self.assertTrue(loaded.is_fitted)

        res = loaded.predict_image(self.bad_img)
        self.assertIsNotNone(res.anomaly_score)


class TestAnomalyPipelineIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        data_root = Path(self.temp_dir.name)
        settings = AppSettings(
            data_root=data_root,
            db_path=data_root / "metadata.db",
            models_root=data_root / "models",
            logs_root=data_root / "logs",
            min_images_per_class=3,
        )
        self.app = create_app(settings=settings)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_train_anomaly_and_inspection(self):
        prod = self.app.product_mgr.create_product("Washer Anomaly Project")

        # Add 5 GOOD images
        img = Image.new("RGB", (64, 64), (180, 180, 180))
        for i in range(5):
            self.app.dataset_mgr.add_image(prod.id, "good", img, f"g_{i}.png")

        # Train anomaly detector
        model_info = self.app.training_engine.train_anomaly(
            product_id=prod.id,
            backbone="resnet18",
            threshold=0.50,
        )

        self.assertEqual(model_info.model_type, "anomaly")
        self.assertEqual(model_info.status, ModelStatus.READY)

        # Inspect using InspectionEngine
        rec = self.app.inspection_engine.inspect_image(prod.id, img, model_id=model_info.model_id)
        self.assertIsNotNone(rec.inspection_id)
        self.assertIn(rec.decision, [InspectionResult.PASS, InspectionResult.REVIEW, InspectionResult.REJECT])

        # Generate heatmap via InspectionEngine
        heatmap = self.app.inspection_engine.generate_heatmap(prod.id, img, model_id=model_info.model_id)
        self.assertIsNotNone(heatmap)


if __name__ == "__main__":
    unittest.main()
