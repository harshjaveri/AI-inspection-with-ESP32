"""
Prediction Processor — Transform raw model output into structured predictions.

Sits between the raw neural network output and the Decision Engine.
Applies softmax, extracts the top class, and formats probabilities.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.data_models import PredictionResult


class PredictionProcessor:
    """
    Converts raw model logits into a clean PredictionResult.
    """

    CLASS_NAMES = ["GOOD", "BAD"]

    def __init__(self, class_names: list[str] | None = None) -> None:
        """
        Args:
            class_names: Ordered class labels matching model output indices.
                         Defaults to ["GOOD", "BAD"].
        """
        self.class_names = class_names or self.CLASS_NAMES

    def process(self, raw_output: torch.Tensor) -> PredictionResult:
        """
        Convert raw logits → PredictionResult.

        Args:
            raw_output: Model output tensor of shape (num_classes,) or (1, num_classes).

        Returns:
            PredictionResult with label, confidence, and per-class probabilities.
        """
        # Ensure 1D
        if raw_output.dim() > 1:
            raw_output = raw_output.squeeze(0)

        # Apply softmax to get probabilities
        probs = F.softmax(raw_output, dim=0)

        # Extract top prediction
        confidence, predicted_idx = torch.max(probs, dim=0)
        label = self.class_names[predicted_idx.item()]

        # Build probability dict
        probabilities = {
            name: round(probs[i].item(), 4)
            for i, name in enumerate(self.class_names)
        }

        return PredictionResult(
            label=label,
            confidence=round(confidence.item(), 4),
            probabilities=probabilities,
        )
