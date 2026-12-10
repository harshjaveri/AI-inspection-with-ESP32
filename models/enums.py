"""
Enumerations used across the AI Visual Inspection Platform.
"""

from enum import Enum


class InspectionResult(Enum):
    """Outcome of a single inspection decision."""
    PASS = "PASS"
    REJECT = "REJECT"
    DEFECT = "REJECT"
    REVIEW = "REVIEW"


class ModelStatus(Enum):
    """Lifecycle status of a trained model."""
    TRAINING = "TRAINING"
    READY = "READY"
    TRAINED = "READY"
    FAILED = "FAILED"
    ARCHIVED = "ARCHIVED"


class DatasetStatus(Enum):
    """Current state of a product's dataset."""
    COLLECTING = "COLLECTING"
    VALIDATED = "VALIDATED"
    READY = "VALIDATED"
    SPLIT = "SPLIT"
    INVALID = "INVALID"
