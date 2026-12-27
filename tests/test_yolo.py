"""Tests for the YOLO detector, dataset builder, and verdict rules."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageDraw

from app_factory import create_app
from config.settings import AppSettings
from core.decision_engine import DecisionEngine
from core.training_engine import TrainingEngine
from ml.yolo_dataset import build_yolo_dataset, find_item_box, read_label_lines
from ml.yolo_detector import YoloInspector, decision_cutoffs, summarize_detections
from models.data_models import DatasetInfo, Detection, TrainingConfig, TrainingMetrics
from models.enums import InspectionResult


def det(conf, defect, label=None):
    return Detection(label or ("bad" if defect else "good"), conf, (0, 0, 10, 10), defect)


def verdict(dets, mode, threshold=0.5):
    return DecisionEngine().decide(summarize_detections(dets, mode), *decision_cutoffs(mode, threshold))


class TestVerdictRules(unittest.TestCase):
    def test_item_mode(self):
        self.assertEqual(verdict([det(0.9, False)], "item"), InspectionResult.PASS)
        self.assertEqual(verdict([det(0.9, True)], "item"), InspectionResult.REJECT)

    def test_one_bad_item_beats_a_more_confident_good_one(self):
        self.assertEqual(verdict([det(0.95, False), det(0.6, True)], "item"), InspectionResult.REJECT)

    def test_empty_frame_never_passes_item_mode(self):
        self.assertEqual(summarize_detections([], "item").label, "NONE")
        self.assertEqual(verdict([], "item"), InspectionResult.REVIEW)
        self.assertEqual(verdict([det(0.1, False)], "item"), InspectionResult.REVIEW)

    def test_weak_good_item_goes_to_review(self):
        self.assertEqual(verdict([det(0.3, False)], "item"), InspectionResult.REVIEW)

    def test_defect_mode(self):
        self.assertEqual(verdict([], "defect"), InspectionResult.PASS)
        self.assertEqual(verdict([det(0.7, True, "crack")], "defect"), InspectionResult.REJECT)
        self.assertEqual(verdict([det(0.35, True, "crack")], "defect", 0.3), InspectionResult.REJECT)
        self.assertEqual(verdict([det(0.6, True, "crack")], "defect", 0.7), InspectionResult.PASS)

    def test_score_counts_review_as_rejected(self):
        results = [
            (summarize_detections([det(0.9, False)], "item"), False),
            (summarize_detections([], "item"), False),
            (summarize_detections([det(0.9, True)], "item"), True),
        ]
        self.assertEqual(TrainingEngine._score_yolo(results, 0.5, "item").confusion_matrix, [[1, 1], [0, 1]])


class TestInspector(unittest.TestCase):
    def test_mode_and_box_conversion(self):
        boxes = SimpleNamespace(
            xyxy=torch.tensor([[1.0, 2.0, 30.0, 40.0]]), conf=torch.tensor([0.8]), cls=torch.tensor([1.0])
        )
        model = mock.Mock(names={0: "good", 1: "bad"})
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        inspector = YoloInspector(model)
        self.assertEqual(inspector.mode, "item")
        res = inspector.predict_image(Image.new("RGB", (64, 64)))
        self.assertEqual((res.label, res.detections[0].box), ("BAD", (1.0, 2.0, 30.0, 40.0)))
        self.assertEqual(YoloInspector(mock.Mock(names={0: "crack"})).mode, "defect")

    def test_missing_checkpoint_is_not_downloaded(self):
        with self.assertRaises(FileNotFoundError):
            YoloInspector.from_checkpoint(Path("nope/yolo11n.pt"))


class TestDataset(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.labels = self.root / "labels"
        self.labels.mkdir()

    def _images(self, name, count, color):
        out = []
        (self.root / name).mkdir()
        for i in range(count):
            img = Image.new("RGB", (200, 150), (30, 30, 30))
            ImageDraw.Draw(img).rectangle([40 + i, 30, 120 + i, 100], fill=color)
            out.append(self.root / name / f"{i}.png")
            img.save(out[-1])
        return out

    def _build(self, good, bad, mode="item"):
        return build_yolo_dataset(good, bad, self.labels, self.root / "out", mode)

    def test_find_item_box(self):
        img = np.full((300, 400, 3), 40, np.uint8)
        img[100:200, 150:300] = (60, 180, 220)
        for got, want in zip(find_item_box(img), (150, 100, 300, 200)):
            self.assertAlmostEqual(got, want, delta=5)

    def test_blank_and_noisy_frames_have_no_item(self):
        rng = np.random.default_rng(0)
        self.assertIsNone(find_item_box(np.full((200, 200, 3), 90, np.uint8)))
        self.assertIsNone(find_item_box(rng.normal(120, 12, (200, 200, 3)).clip(0, 255).astype(np.uint8)))

    def test_item_dataset(self):
        good, bad = self._images("good", 10, (200, 200, 0)), self._images("bad", 10, (0, 0, 200))
        ds = self._build(good, bad)
        self.assertEqual({s: len(v) for s, v in ds.splits.items()}, {"train": 12, "val": 4, "test": 4})
        for split, items in ds.splits.items():
            self.assertEqual({label for _, label in items}, {"good", "bad"})
            for path, label in items:
                line = (self.root / "out" / "labels" / split / f"{path.stem}.txt").read_text()
                self.assertEqual(line[0], "0" if label == "good" else "1")
        self.assertTrue(ds.preview_path.exists())

    def test_duplicates_cannot_leak_between_splits(self):
        good, bad = self._images("good", 10, (200, 200, 0)), self._images("bad", 10, (0, 0, 200))
        copy = good[0].with_name("copy.png")
        copy.write_bytes(good[0].read_bytes())
        self.assertEqual(self._build(good + [copy], bad).duplicates, 1)
        clash = bad[0].with_name("clash.png")
        clash.write_bytes(good[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "both good/ and bad/"):
            self._build(good, bad + [clash])

    def test_defect_dataset_skips_unlabelled_bad_images(self):
        good, bad = self._images("good", 10, (200, 200, 0)), self._images("bad", 10, (0, 0, 200))
        with self.assertRaisesRegex(ValueError, "classes.txt"):
            self._build(good, bad, "defect")
        (self.labels / "classes.txt").write_text("crack\n")
        for p in bad[:8]:
            (self.labels / f"{p.stem}.txt").write_text("0 0.5 0.5 0.1 0.1")
        ds = self._build(good, bad, "defect")
        self.assertEqual(len(ds.skipped), 2)
        self.assertEqual(sum(len(v) for v in ds.splits.values()), 18)

    def test_bad_label_files_are_reported(self):
        f = self.labels / "x.txt"
        for text in ("5 0.5 0.5 0.1 0.1", "0 0.5 0.5 0.1", "0 50 50 10 10", "a b c d e"):
            f.write_text(text)
            with self.assertRaises(ValueError):
                read_label_lines(f, 1)


class TestPlatformIntegration(unittest.TestCase):
    def test_registered_yolo_uses_its_own_threshold_and_logs_boxes(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            app = create_app(AppSettings(root, root / "models", root / "logs", root / "m.db"))
            pid = app.product_mgr.create_product("Pen").id
            artifact = root / "best.pt"
            artifact.write_bytes(b"weights")
            info = app.model_registry.register_model(
                pid, None, TrainingConfig(threshold=0.4, yolo_mode="item"),
                TrainingMetrics(1, 1, 1, 1, [[1, 0], [0, 1]], map50=0.9), DatasetInfo(pid),
                model_type="yolo", artifact_path=artifact,
            )
            self.assertEqual(info.model_path.read_bytes(), b"weights")
            stored = app.model_registry.get_model(info.model_id)
            self.assertEqual((stored.model_type, stored.training_config.yolo_mode), ("yolo", "item"))

            fake = mock.Mock(spec=YoloInspector)
            fake.predict_image.return_value = summarize_detections([det(0.45, False)], "item")
            with mock.patch("ml.yolo_detector.YoloInspector.from_checkpoint", return_value=fake):
                rec = app.inspection_engine.inspect_image(pid, np.zeros((8, 8, 3), np.uint8), info.model_id)
            self.assertEqual(rec.decision, InspectionResult.PASS)  # 0.45 >= its 0.40, below global 0.85
            app.inspection_logger.log_inspection(rec)
            logged = app.inspection_logger.get_inspections(pid)[0]
            self.assertEqual(logged["prediction"]["detections"][0]["label"], "good")


if __name__ == "__main__":
    unittest.main()
