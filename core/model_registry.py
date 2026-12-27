"""
Model Registry — Storage, versioning, and retrieval of trained models.

Each product can have multiple model versions. The registry handles:
- Auto-incrementing version numbers
- Saving/loading PyTorch state dicts
- Storing training config and metrics alongside the model
- Querying for the latest READY model
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from config.logging_config import get_logger
from models.data_models import (
    DatasetInfo,
    ModelInfo,
    TrainingConfig,
    TrainingMetrics,
)
from models.enums import ModelStatus
from storage.metadata_store import MetadataStore

logger = get_logger(__name__)


def _serialize_value(obj):
    """Helper to convert dataclass fields for JSON storage."""
    if hasattr(obj, 'to_dict'):
        return obj.to_dict()
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return obj


class ModelRegistry:
    """
    Stores, versions, and retrieves trained models.
    Each product can have multiple model versions.
    """

    def __init__(
        self,
        models_root: Path,
        metadata_store: MetadataStore,
    ) -> None:
        self.models_root = Path(models_root)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.metadata_store = metadata_store
        logger.info("ModelRegistry initialized at %s", self.models_root)

    def register_model(
        self,
        product_id: str,
        model_state: dict | None,
        config: TrainingConfig,
        metrics: TrainingMetrics,
        dataset_snapshot: DatasetInfo,
        model_type: str = "classifier",
        artifact_path: Path | None = None,
    ) -> ModelInfo:
        """
        Save a trained model and its metadata.
        Auto-increments the version number for the product.

        Args:
            product_id: The product this model belongs to.
            model_state: PyTorch model state_dict or anomaly detector state dict.
            config: Training configuration used.
            metrics: Evaluation metrics.
            dataset_snapshot: Dataset info at time of training.
            model_type: Model algorithm type ('classifier', 'anomaly' or 'yolo').
            artifact_path: Finished checkpoint file to copy instead of saving model_state.

        Returns:
            The registered ModelInfo.
        """
        # Determine next version
        existing = self.metadata_store.list_model_infos(product_id)
        next_version = max((m["version"] for m in existing), default=0) + 1

        model_id = f"{product_id}-v{next_version}"

        # Create model directory
        model_dir = self.models_root / product_id / f"v{next_version}"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "model.pt"

        # Save weights
        if artifact_path is not None:
            shutil.copy2(artifact_path, model_path)
        else:
            torch.save(model_state, model_path)
        logger.info("Saved model weights to %s", model_path)

        # Save metadata to database
        from datetime import timezone
        now = datetime.now(timezone.utc)
        config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        config_dict["model_type"] = model_type

        self.metadata_store.save_model_info(
            model_id=model_id,
            product_id=product_id,
            version=next_version,
            status=ModelStatus.READY.value,
            model_path=str(model_path),
            created_at=now,
            training_config=config_dict,
            metrics=metrics.to_dict(),
            dataset_snapshot=dataset_snapshot.to_dict() if dataset_snapshot else None,
        )

        model_info = ModelInfo(
            model_id=model_id,
            product_id=product_id,
            version=next_version,
            status=ModelStatus.READY,
            model_path=model_path,
            created_at=now,
            training_config=config,
            metrics=metrics,
            dataset_snapshot=dataset_snapshot,
            model_type=model_type,
        )

        logger.info(
            "Registered model '%s' (v%d, type=%s) for product '%s' - F1=%.4f",
            model_id, next_version, model_type, product_id, metrics.f1_score,
        )
        return model_info

    def get_model(self, model_id: str) -> ModelInfo:
        """
        Retrieve model metadata by model_id.

        Raises:
            KeyError: If the model doesn't exist.
        """
        data = self.metadata_store.load_model_info(model_id)
        if data is None:
            raise KeyError(f"Model '{model_id}' not found")
        return ModelInfo.from_dict(data)

    def get_latest_model(self, product_id: str) -> Optional[ModelInfo]:
        """Get the most recent READY model for a product."""
        data = self.metadata_store.get_latest_model(product_id)
        if data is None:
            return None
        return ModelInfo.from_dict(data)

    def get_active_model(self, product_id: str) -> Optional[ModelInfo]:
        """Alias for get_latest_model."""
        return self.get_latest_model(product_id)

    def update_model_threshold(self, product_id: str, model_version: str, threshold: float) -> None:
        """Update decision threshold for a model."""
        self.metadata_store.update_model_threshold(model_version, threshold)

    def list_models(self, product_id: str | None = None) -> list[ModelInfo]:
        """List all models, optionally filtered by product."""
        rows = self.metadata_store.list_model_infos(product_id)
        return [ModelInfo.from_dict(r) for r in rows]

    def load_model_weights(self, model_id: str) -> dict:
        """
        Load the PyTorch state dict from disk.

        Raises:
            KeyError: If the model doesn't exist.
            FileNotFoundError: If the model file is missing.
        """
        model_info = self.get_model(model_id)
        if model_info.model_path is None or not model_info.model_path.exists():
            raise FileNotFoundError(
                f"Model file for '{model_id}' not found at {model_info.model_path}"
            )
        state_dict = torch.load(
            model_info.model_path,
            map_location="cpu",
            weights_only=True,
        )
        logger.info("Loaded weights for model '%s'", model_id)
        return state_dict

    def delete_model(self, model_id: str) -> None:
        """Remove a model and its artifacts from disk and database."""
        try:
            model_info = self.get_model(model_id)
            # Delete model file
            if model_info.model_path and model_info.model_path.exists():
                model_dir = model_info.model_path.parent
                shutil.rmtree(model_dir, ignore_errors=True)
                logger.info("Deleted model files at %s", model_dir)
        except KeyError:
            pass

        self.metadata_store.delete_model_info(model_id)
        logger.info("Deleted model '%s'", model_id)

    def set_status(self, model_id: str, status: ModelStatus) -> None:
        """Update a model's lifecycle status."""
        self.metadata_store.update_model_status(model_id, status.value)
        logger.info("Model '%s' status -> %s", model_id, status.value)
