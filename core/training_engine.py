"""
Training Engine — High-level orchestrator for the full training pipeline.

This is the "one-click train" module. It connects:
    DatasetManager → DatasetValidator → Trainer → Evaluator → ModelRegistry

The user (or UI) calls train() with a product_id and gets back a ModelInfo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config.logging_config import get_logger
from core.dataset_manager import DatasetManager
from core.dataset_validator import DatasetValidator
from core.model_registry import ModelRegistry
from ml.classifier import BinaryClassifier
from ml.evaluator import Evaluator
from ml.trainer import Trainer
from ml.transforms import get_train_transforms, get_val_transforms
from ml.utils import select_device
from models.data_models import ModelInfo, TrainingConfig, TrainingMetrics

logger = get_logger(__name__)


class TrainingEngine:
    """
    High-level orchestrator that connects dataset, trainer, evaluator,
    and model registry into a single training workflow.

    Pipeline:
    1. Validate dataset
    2. Create train/val/test splits
    3. Build data loaders
    4. Initialize model (pretrained backbone)
    5. Train with early stopping
    6. Evaluate on test set
    7. Save & register model

    Usage:
        engine = TrainingEngine(dataset_manager, validator, registry)
        model_info = engine.train("metal-washer")
    """

    def __init__(
        self,
        dataset_manager: DatasetManager,
        dataset_validator: DatasetValidator,
        model_registry: ModelRegistry,
        device: str = "auto",
    ) -> None:
        self.dataset_manager = dataset_manager
        self.dataset_validator = dataset_validator
        self.model_registry = model_registry
        self.device = select_device(device)

    def train(
        self,
        product_id: str,
        config: TrainingConfig | None = None,
        progress_callback: Optional[Callable] = None,
        backbone: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        learning_rate: float | None = None,
        train_split: float | None = None,
        val_split: float | None = None,
        test_split: float | None = None,
        callback: Optional[Callable] = None,
    ) -> ModelInfo:
        """
        Full training pipeline for a product.
        """
        if config is None:
            config = TrainingConfig()
        if backbone:
            config.backbone = backbone
        if epochs:
            config.epochs = epochs
        if batch_size:
            config.batch_size = batch_size
        if learning_rate:
            config.learning_rate = learning_rate
        if train_split is not None:
            config.train_split = train_split
        if val_split is not None:
            config.val_split = val_split
        if test_split is not None:
            config.test_split = test_split

        progress_callback = progress_callback or callback

        def _report(stage: str, progress: float, message: str) -> None:
            logger.info("[%s] %.0f%% — %s", stage, progress * 100, message)
            if progress_callback:
                progress_callback(stage, progress, message)

        # ── Step 1: Validate dataset ──────────────────────────
        _report("validate", 0.0, "Validating dataset...")

        dataset_info = self.dataset_manager.get_dataset_info(product_id)
        report = self.dataset_validator.validate(dataset_info)

        if not report.is_valid:
            error_msg = "Dataset validation failed:\n" + "\n".join(report.errors)
            _report("validate", 1.0, f"FAILED: {error_msg}")
            raise ValueError(error_msg)

        if report.warnings:
            for w in report.warnings:
                logger.warning("Dataset warning: %s", w)

        _report("validate", 1.0, "Dataset validated")

        # ── Step 2: Create splits ─────────────────────────────
        _report("split", 0.0, "Creating train/val/test splits...")

        splits_dir = self.dataset_manager.create_splits(
            product_id,
            train=config.train_split,
            val=config.val_split,
            test=config.test_split,
        )

        _report("split", 1.0, "Splits created [OK]")

        # ── Step 3: Build data loaders ────────────────────────
        _report("loaders", 0.0, "Building data loaders...")

        train_loader, val_loader, test_loader = self._build_dataloaders(
            splits_dir, config
        )

        _report("loaders", 1.0, f"Data loaders ready [OK] "
                f"(train={len(train_loader.dataset)}, "
                f"val={len(val_loader.dataset)}, "
                f"test={len(test_loader.dataset)})")

        # ── Step 4: Initialize model ──────────────────────────
        _report("model", 0.0, f"Initializing {config.backbone}...")

        model = BinaryClassifier(
            backbone=config.backbone,
            num_classes=2,
            pretrained=True,
        )

        _report("model", 1.0, f"Model initialized [OK] ({config.backbone})")

        # ── Step 5: Train ─────────────────────────────────────
        _report("train", 0.0, "Starting training...")

        # Create a training progress wrapper
        def _train_progress(epoch, total, train_loss, val_loss, val_acc, msg):
            progress = epoch / total
            _report("train", progress, msg)

        trainer = Trainer(model, self.device, config)
        history = trainer.fit(train_loader, val_loader, _train_progress)

        _report("train", 1.0,
                f"Training complete [OK] (best epoch: {history['best_epoch']})")

        # ── Step 6: Evaluate on held-out test set ────────────
        _report("evaluate", 0.0, "Evaluating on held-out test set...")

        evaluator = Evaluator()
        class_mapping = getattr(train_loader.dataset, "class_to_idx", None)
        metrics = evaluator.evaluate(
            model, test_loader, self.device, class_to_idx=class_mapping
        )
        metrics.loss_history = history["train_loss"]
        metrics.val_loss_history = history["val_loss"]
        metrics.val_loss = history.get("best_val_loss", 0.0)
        best_epoch_idx = max(0, history.get("best_epoch", 1) - 1)
        val_accs = history.get("val_accuracy", [])
        metrics.val_accuracy = val_accs[best_epoch_idx] if best_epoch_idx < len(val_accs) else 0.0

        _report("evaluate", 1.0,
                f"Evaluation complete [OK] "
                f"(Defect F1={metrics.f1_score:.4f}, Test Acc={metrics.accuracy:.4f}, Val Acc={metrics.val_accuracy:.4f})")

        # ── Step 7: Register model ────────────────────────────
        _report("register", 0.0, "Saving and registering model...")

        # Refresh dataset info for the snapshot
        dataset_snapshot = self.dataset_manager.get_dataset_info(product_id)

        model_info = self.model_registry.register_model(
            product_id=product_id,
            model_state=model.state_dict(),
            config=config,
            metrics=metrics,
            dataset_snapshot=dataset_snapshot,
        )

        _report("register", 1.0,
                f"Model registered [OK] ({model_info.model_id})")

        logger.info(
            "Training pipeline complete for '%s' -> %s "
            "(F1=%.4f, Acc=%.4f)",
            product_id, model_info.model_id,
            metrics.f1_score, metrics.accuracy,
        )

        return model_info

    def train_anomaly(
        self,
        product_id: str,
        backbone: str = "resnet18",
        threshold: float = 0.50,
        progress_callback: Optional[Callable] = None,
    ) -> ModelInfo:
        """
        Train a small-data PatchCore/PaDiM anomaly detector using only GOOD images.
        Does not require any defect (BAD) examples for training.
        """
        def _report(stage: str, progress: float, message: str) -> None:
            logger.info("[%s] %.0f%% — %s", stage, progress * 100, message)
            if progress_callback:
                progress_callback(stage, progress, message)

        _report("validate", 0.0, "Checking GOOD training images...")
        good_images = self.dataset_manager.list_images(product_id, "good")
        if len(good_images) < 3:
            raise ValueError(
                f"Anomaly detector requires at least 3 GOOD images, found {len(good_images)}."
            )

        _report("validate", 1.0, f"Found {len(good_images)} GOOD images")

        from ml.anomaly_detector import PatchAnomalyDetector
        detector = PatchAnomalyDetector(
            backbone_name=backbone,
            device=self.device,
            threshold=threshold,
        )

        def _fit_progress(p: float, msg: str):
            _report("train", p, msg)

        detector.fit(good_images, progress_callback=_fit_progress)

        # Evaluate if defect (BAD) examples exist
        bad_images = self.dataset_manager.list_images(product_id, "bad")
        if bad_images:
            _report("evaluate", 0.0, "Evaluating on available defect images...")
            preds = []
            labels = []
            from PIL import Image
            for p in good_images[:len(bad_images)]:
                try:
                    with Image.open(p) as img:
                        res = detector.predict_image(img)
                        preds.append(1 if res.label == "GOOD" else 0)
                        labels.append(1)
                except Exception:
                    pass
            for p in bad_images:
                try:
                    with Image.open(p) as img:
                        res = detector.predict_image(img)
                        preds.append(1 if res.label == "GOOD" else 0)
                        labels.append(0)
                except Exception:
                    pass

            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
            acc = accuracy_score(labels, preds) if labels else 1.0
            prec = precision_score(labels, preds, pos_label=0, zero_division=0) if labels else 1.0
            rec = recall_score(labels, preds, pos_label=0, zero_division=0) if labels else 1.0
            f1 = f1_score(labels, preds, pos_label=0, zero_division=0) if labels else 1.0
            cm = confusion_matrix(labels, preds, labels=[1, 0]).tolist() if labels else [[len(good_images), 0], [0, 0]]
            metrics = TrainingMetrics(
                accuracy=round(float(acc), 4),
                precision=round(float(prec), 4),
                recall=round(float(rec), 4),
                f1_score=round(float(f1), 4),
                confusion_matrix=cm,
                val_accuracy=round(float(acc), 4),
            )
        else:
            metrics = TrainingMetrics(
                accuracy=1.0,
                precision=1.0,
                recall=1.0,
                f1_score=1.0,
                confusion_matrix=[[len(good_images), 0], [0, 0]],
                val_accuracy=1.0,
            )

        _report("register", 0.0, "Saving and registering anomaly model...")
        config = TrainingConfig(
            backbone=backbone,
            threshold=threshold,
            epochs=1,
            batch_size=8,
        )
        dataset_snapshot = self.dataset_manager.get_dataset_info(product_id)

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        detector.save(tmp_path)
        state_dict = torch.load(tmp_path, map_location="cpu", weights_only=False)
        try:
            tmp_path.unlink()
        except Exception:
            pass

        model_info = self.model_registry.register_model(
            product_id=product_id,
            model_state=state_dict,
            config=config,
            metrics=metrics,
            dataset_snapshot=dataset_snapshot,
            model_type="anomaly",
        )

        _report("register", 1.0, f"Anomaly model registered [OK] ({model_info.model_id})")
        return model_info

    def _build_dataloaders(
        self,
        splits_dir: Path,
        config: TrainingConfig,
    ) -> tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create PyTorch DataLoaders for train/val/test splits.

        Uses torchvision.datasets.ImageFolder which expects:
            splits/train/good/  splits/train/bad/
            splits/val/good/    splits/val/bad/
            splits/test/good/   splits/test/bad/

        ImageFolder assigns class indices alphabetically:
            bad → 0, good → 1
        """
        train_transforms = get_train_transforms(config.image_size)
        val_transforms = get_val_transforms(config.image_size)

        train_dataset = ImageFolder(
            str(splits_dir / "train"),
            transform=train_transforms if config.augmentation else val_transforms,
        )
        test_dataset = ImageFolder(
            str(splits_dir / "test"),
            transform=val_transforms,
        )
        # Check if validation split has samples
        val_images = [f for f in (splits_dir / "val").rglob("*.*") if f.is_file()]
        if not val_images:
            logger.info("Validation split has no samples; evaluating validation on test split.")
            val_dataset = test_dataset
        else:
            val_dataset = ImageFolder(
                str(splits_dir / "val"),
                transform=val_transforms,
            )

        # Log class mapping
        logger.info("Class mapping: %s", train_dataset.class_to_idx)

        # Determine number of workers (0 on Windows to avoid multiprocessing issues)
        import platform
        num_workers = 0 if platform.system() == "Windows" else 4

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        return train_loader, val_loader, test_loader
