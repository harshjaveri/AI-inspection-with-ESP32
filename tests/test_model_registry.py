"""
Unit tests for ModelRegistry — save, load, list, delete model checkpoints.
"""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import torch

from core.model_registry import ModelRegistry
from models.data_models import DatasetInfo, ModelInfo, TrainingConfig, TrainingMetrics
from models.enums import ModelStatus
from storage.metadata_store import MetadataStore


class TestModelRegistry(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.models_root = self.root / "models"
        self.models_root.mkdir()
        self.db_path = self.root / "metadata.db"

        self.store = MetadataStore(self.db_path)
        self.registry = ModelRegistry(
            models_root=self.models_root,
            metadata_store=self.store,
        )

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self.store.save_product(
            product_id="test-prod",
            name="Test Product",
            created_at=now,
            updated_at=now,
        )

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def _dummy_state_dict(self):
        """Minimal fake model state dict."""
        return {"layer.weight": torch.randn(2, 3)}

    def _dummy_config(self):
        return TrainingConfig(epochs=5, backbone="resnet18")

    def _dummy_metrics(self):
        return TrainingMetrics(
            accuracy=0.90, precision=0.88, recall=0.85,
            f1_score=0.86, confusion_matrix=[[40, 5], [7, 48]],
        )

    def _dummy_snapshot(self):
        return DatasetInfo(product_id="test-prod", good_count=20, bad_count=20, total_count=40)

    # ── Register model ───────────────────────────────────────

    def test_register_model_returns_model_info(self):
        info = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.assertIsInstance(info, ModelInfo)
        self.assertEqual(info.product_id, "test-prod")
        self.assertEqual(info.status, ModelStatus.TRAINED)

    def test_register_model_saves_checkpoint_file(self):
        info = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.assertTrue(info.model_path.exists())

    def test_register_increments_version(self):
        info1 = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        info2 = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.assertGreater(info2.version, info1.version)

    # ── Get model ────────────────────────────────────────────

    def test_get_model_returns_registered_model(self):
        info = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        fetched = self.registry.get_model(info.model_id)
        self.assertEqual(fetched.model_id, info.model_id)

    def test_get_model_nonexistent_raises(self):
        with self.assertRaises(Exception):
            self.registry.get_model("nonexistent-model-id")

    # ── List models ──────────────────────────────────────────

    def test_list_models_empty(self):
        models = self.registry.list_models("test-prod")
        self.assertEqual(len(models), 0)

    def test_list_models_after_registration(self):
        self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        models = self.registry.list_models("test-prod")
        self.assertEqual(len(models), 2)

    # ── Delete model ─────────────────────────────────────────

    def test_delete_model_removes_from_db(self):
        info = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.registry.delete_model(info.model_id)
        models = self.registry.list_models("test-prod")
        self.assertEqual(len(models), 0)

    # ── Status update ────────────────────────────────────────

    def test_set_status(self):
        info = self.registry.register_model(
            product_id="test-prod",
            model_state=self._dummy_state_dict(),
            config=self._dummy_config(),
            metrics=self._dummy_metrics(),
            dataset_snapshot=self._dummy_snapshot(),
        )
        self.registry.set_status(info.model_id, ModelStatus.ARCHIVED)
        updated = self.registry.get_model(info.model_id)
        self.assertEqual(updated.status, ModelStatus.ARCHIVED)


if __name__ == "__main__":
    unittest.main()
