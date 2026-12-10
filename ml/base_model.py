"""
Base Model Interface — Unified abstraction for inspection algorithms.

Provides a common interface so that both supervised classifiers (BinaryClassifier)
and unsupervised small-data anomaly detectors (PatchCore / PaDiM) can be used
interchangeably by the InferenceEngine and Dashboard without code duplication.
"""

from __future__ import annotations

import abc
from typing import Optional
import numpy as np
from PIL import Image

from models.data_models import PredictionResult


class BaseInspectionModel(abc.ABC):
    """
    Abstract interface for all inspection models (classification & anomaly detection).
    """

    @property
    @abc.abstractmethod
    def model_type(self) -> str:
        """Type identifier: 'classifier' or 'anomaly'."""
        pass

    @abc.abstractmethod
    def predict_image(self, pil_image: Image.Image) -> PredictionResult:
        """
        Run inference on a single PIL RGB Image.

        Returns:
            PredictionResult with label, confidence, probabilities, and defect_score.
        """
        pass

    def generate_heatmap(self, pil_image: Image.Image) -> Optional[np.ndarray]:
        """
        Optional spatial anomaly heatmap (H, W) float values in [0.0, 1.0].
        Defaults to None for models that do not produce spatial maps.
        """
        return None

    def eval(self) -> None:
        """Set model to evaluation mode."""
        pass

    def to(self, device: str) -> BaseInspectionModel:
        """Move model to specified device."""
        return self
