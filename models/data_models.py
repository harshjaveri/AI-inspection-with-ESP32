"""
Canonical data models for the AI Visual Inspection Platform.

These dataclasses are the shared language between all modules.
No module should invent its own ad-hoc dicts — use these instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from models.enums import InspectionResult, ModelStatus, DatasetStatus


# ── Helpers ───────────────────────────────────────────────────

def _now() -> datetime:
    """UTC-aware current timestamp."""
    return datetime.now(timezone.utc)


def _serialize(obj):
    """Custom JSON serializer for dataclass fields."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (ModelStatus, DatasetStatus, InspectionResult)):
        return obj.value
    raise TypeError(f"Cannot serialize {type(obj)}")


# ── Product ───────────────────────────────────────────────────

@dataclass
class Product:
    """
    A named inspection project (e.g. 'Metal Washer').
    Each product owns its own dataset and model namespace.
    """
    product_id: str              # slug: "metal-washer"
    name: str                    # display: "Metal Washer"
    description: str = ""
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)

    @property
    def id(self) -> str:
        return self.product_id

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_serialize, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> Product:
        data = data.copy()
        for key in ("created_at", "updated_at"):
            if key in data and isinstance(data[key], str):
                data[key] = datetime.fromisoformat(data[key])
        return cls(**data)


# ── Dataset ───────────────────────────────────────────────────

@dataclass
class DatasetInfo:
    """Snapshot of a product's image dataset."""
    product_id: str
    good_count: int = 0
    bad_count: int = 0
    total_count: int = 0
    status: DatasetStatus = DatasetStatus.COLLECTING
    good_dir: Optional[Path] = None
    bad_dir: Optional[Path] = None
    split_dir: Optional[Path] = None
    duplicates_found: int = 0
    invalid_files: int = 0

    @property
    def total_images(self) -> int:
        return self.total_count

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_serialize, indent=2)


@dataclass
class DatasetValidationReport:
    """Result of pre-training dataset quality checks."""
    is_valid: bool
    good_count: int
    bad_count: int
    total_count: int
    class_balance_ratio: float       # min_class / max_class  (1.0 = perfect)
    duplicate_count: int
    invalid_file_count: int
    resolution_warnings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_trainable(self) -> bool:
        return self.is_valid and len(self.errors) == 0

    @property
    def status(self) -> DatasetStatus:
        if self.is_valid:
            return DatasetStatus.VALIDATED
        return DatasetStatus.COLLECTING if self.total_count == 0 else DatasetStatus.INVALID

    @property
    def rejection_reason(self) -> str:
        if self.errors:
            return "; ".join(self.errors)
        return "Dataset does not meet minimum requirements."

    @property
    def checks(self) -> list[dict]:
        c = [
            {
                "name": "Sample Count",
                "passed": self.good_count >= 5 and self.bad_count >= 5,
                "severity": "error" if (self.good_count < 5 or self.bad_count < 5) else "info",
                "message": f"{self.good_count} GOOD, {self.bad_count} BAD images"
            },
            {
                "name": "Class Balance",
                "passed": self.class_balance_ratio >= 0.33,
                "severity": "warning" if self.class_balance_ratio < 0.33 else "info",
                "message": f"Ratio: {self.class_balance_ratio:.2f}"
            },
            {
                "name": "File Integrity",
                "passed": self.invalid_file_count == 0,
                "severity": "error" if self.invalid_file_count > 0 else "info",
                "message": f"{self.invalid_file_count} unreadable images"
            },
            {
                "name": "Duplicate Check",
                "passed": self.duplicate_count == 0,
                "severity": "warning" if self.duplicate_count > 0 else "info",
                "message": f"{self.duplicate_count} potential duplicate(s) detected"
            }
        ]
        for err in self.errors:
            if not any(err in x["message"] for x in c):
                c.append({"name": "Validation Error", "passed": False, "severity": "error", "message": err})
        for warn in self.warnings:
            if not any(warn in x["message"] for x in c):
                c.append({"name": "Validation Warning", "passed": False, "severity": "warning", "message": warn})
        return c


# ── Training ──────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """Hyperparameters for a training run."""
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    image_size: int = 224
    backbone: str = "resnet18"       # timm model name
    patience: int = 5                # early stopping patience
    train_split: float = 0.8
    val_split: float = 0.0
    test_split: float = 0.2
    augmentation: bool = True
    threshold: float = 0.85
    yolo_mode: str = ""              # "item" | "defect" (YOLO models only)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainingConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class TrainingMetrics:
    """Evaluation results after training."""
    accuracy: float                     # Test overall accuracy
    precision: float                    # Test defect precision (BAD class)
    recall: float                       # Test defect recall (BAD class)
    f1_score: float                     # Test defect F1 score (BAD class)
    confusion_matrix: list[list[int]]   # [[TN, FP], [FN, TP]] where Positive = BAD
    roc_auc: float = 0.0                # Test ROC-AUC for defect detection
    val_accuracy: float = 0.0           # Best validation accuracy from validation split
    val_loss: float = 0.0               # Best validation loss from validation split
    loss_history: list[float] = field(default_factory=list)
    val_loss_history: list[float] = field(default_factory=list)
    map50: Optional[float] = None       # YOLO box mAP@0.5 on the test split
    map50_95: Optional[float] = None    # YOLO box mAP@0.5:0.95 on the test split

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainingMetrics:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# ── Model ─────────────────────────────────────────────────────

@dataclass
class ModelInfo:
    """A trained model artifact with full provenance."""
    model_id: str                    # e.g. "metal-washer-v1"
    product_id: str
    version: int
    status: ModelStatus
    model_path: Optional[Path] = None
    created_at: datetime = field(default_factory=_now)
    training_config: Optional[TrainingConfig] = None
    metrics: Optional[TrainingMetrics] = None
    dataset_snapshot: Optional[DatasetInfo] = None
    model_type: str = "classifier"   # "classifier" | "anomaly" | "yolo"
    _threshold: float = 0.85

    @property
    def model_version(self) -> str:
        return self.model_id

    @property
    def threshold(self) -> float:
        if self.training_config and hasattr(self.training_config, "threshold"):
            return getattr(self.training_config, "threshold", 0.85)
        return getattr(self, "_threshold", 0.85)

    @threshold.setter
    def threshold(self, val: float) -> None:
        self._threshold = float(val)
        if self.training_config:
            self.training_config.threshold = float(val)

    def to_dict(self) -> dict:
        d = asdict(self)
        if "_threshold" in d:
            del d["_threshold"]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_serialize, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> ModelInfo:
        data = data.copy()
        if "status" in data and isinstance(data["status"], str):
            data["status"] = ModelStatus(data["status"])
        if "created_at" in data and isinstance(data["created_at"], str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if "model_path" in data and data["model_path"] is not None:
            data["model_path"] = Path(data["model_path"])
        if "model_type" not in data:
            if "training_config" in data and isinstance(data["training_config"], dict):
                data["model_type"] = data["training_config"].get("model_type", "classifier")
            else:
                data["model_type"] = "classifier"
        if "training_config" in data and isinstance(data["training_config"], dict):
            data["training_config"] = TrainingConfig.from_dict(data["training_config"])
        if "metrics" in data and isinstance(data["metrics"], dict):
            data["metrics"] = TrainingMetrics.from_dict(data["metrics"])
        # dataset_snapshot left as dict for simplicity — can be deserialized if needed
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# ── Inspection ────────────────────────────────────────────────

@dataclass
class Detection:
    """One YOLO box in original-image pixels."""
    label: str
    confidence: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2
    is_defect: bool


@dataclass
class PredictionResult:
    """Raw output from the classifier, anomaly detector or YOLO."""
    label: str                       # "GOOD", "BAD", or "NONE" (YOLO found no product)
    confidence: float                # 0.0 – 1.0
    probabilities: dict[str, float] = field(default_factory=dict)
    # e.g. {"GOOD": 0.947, "BAD": 0.053}
    anomaly_score: Optional[float] = None
    heatmap: Optional[list[list[float]]] = None
    detections: Optional[list[Detection]] = None   # YOLO only

    @property
    def defect_score(self) -> float:
        if self.anomaly_score is not None:
            return float(self.anomaly_score)
        return self.probabilities.get("BAD", 0.0)


@dataclass
class InspectionRecord:
    """One completed inspection event — the audit trail entry."""
    inspection_id: str
    product_id: str
    model_id: str
    image_path: Optional[Path] = None
    prediction: Optional[PredictionResult] = None
    decision: InspectionResult = InspectionResult.REVIEW
    timestamp: datetime = field(default_factory=_now)
    review_notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_serialize, indent=2)
