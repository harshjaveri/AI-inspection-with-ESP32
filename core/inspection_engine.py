"""
Inspection Engine — Orchestrates real-time visual inspection for a product.

Combines ModelRegistry, InferenceEngine, and DecisionEngine to run end-to-end
inspection on a product image and generate an InspectionRecord.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Optional
from PIL import Image
import numpy as np

from config.logging_config import get_logger
from core.decision_engine import DecisionEngine
from core.inference_engine import InferenceEngine
from core.model_registry import ModelRegistry
from ml.yolo_detector import decision_cutoffs
from models.data_models import InspectionRecord
from models.enums import InspectionResult

logger = get_logger(__name__)


class InspectionEngine:
    """
    High-level engine that runs end-to-end inspection on images for a product.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        inference_engine: InferenceEngine,
        decision_engine: DecisionEngine,
    ) -> None:
        self.model_registry = model_registry
        self.inference_engine = inference_engine
        self.decision_engine = decision_engine

    def inspect_image(
        self,
        product_id: str,
        image: Path | np.ndarray | Image.Image,
        model_id: str | None = None,
        image_name: str = "image.png",
        pass_threshold: float | None = None,
        reject_threshold: float | None = None,
    ) -> InspectionRecord:
        """
        Run end-to-end inspection for a given product and image.

        Args:
            product_id: Product ID being inspected.
            image: Image path, numpy array, or PIL Image.
            model_id: Specific model ID to use (default: active/latest model).
            image_name: File name or identifier for the image.
            pass_threshold: Optional override for pass confidence threshold.
            reject_threshold: Optional override for reject confidence threshold.

        Returns:
            InspectionRecord with decision from DecisionEngine.

        Raises:
            RuntimeError: If no trained model exists for the product.
            ValueError: If the model is incompatible or image is invalid.
        """
        t0 = time.time()

        # 1. Resolve model
        if model_id:
            active_model = self.model_registry.get_model(model_id)
            if active_model.product_id != product_id:
                raise ValueError(
                    f"Model '{model_id}' belongs to product '{active_model.product_id}', "
                    f"not requested product '{product_id}'"
                )
        else:
            active_model = self.model_registry.get_active_model(product_id)
            if not active_model:
                models = self.model_registry.list_models(product_id)
                if not models:
                    raise RuntimeError(
                        f"No trained model found for product '{product_id}'. "
                        f"Train a model first before inspecting images."
                    )
                active_model = models[-1]

        # 2. Load model safely
        self.inference_engine.load_model(active_model.model_id, product_id=product_id)

        # 3. Run prediction
        prediction = self.inference_engine.predict(image)

        # 4. Determine thresholds (prefer model-calibrated threshold for reject)
        eff_reject = (
            reject_threshold
            if reject_threshold is not None
            else getattr(active_model, "threshold", self.decision_engine.reject_threshold)
        )
        if pass_threshold is not None:
            eff_pass = pass_threshold
        elif active_model.model_type == "yolo":
            # Box confidences are not softmax probabilities; use the cutoff
            # calibrated for this model on its validation split.
            eff_pass, _ = decision_cutoffs(active_model.training_config.yolo_mode, eff_reject)
        else:
            eff_pass = self.decision_engine.pass_threshold

        # 5. Delegate verdict to dedicated DecisionEngine
        verdict = self.decision_engine.decide(
            prediction,
            pass_threshold=eff_pass,
            reject_threshold=eff_reject,
        )

        latency_ms = (time.time() - t0) * 1000

        record = InspectionRecord(
            inspection_id=str(uuid.uuid4())[:8],
            product_id=product_id,
            model_id=active_model.model_id,
            prediction=prediction,
            decision=verdict,
        )

        logger.info(
            "Inspected product '%s' with model '%s' -> Verdict: %s (Defect Score: %.2f, Latency: %.1fms)",
            product_id, active_model.model_id, verdict.value, prediction.defect_score, latency_ms,
        )

        return record

    def generate_heatmap(
        self,
        product_id: str,
        image: Path | np.ndarray | Image.Image,
        model_id: str | None = None,
    ) -> Optional[np.ndarray]:
        """
        Generate spatial anomaly heatmap if the loaded model supports it.

        Returns:
            (H, W) float numpy array in [0.0, 1.0], or None.
        """
        if model_id:
            active_model = self.model_registry.get_model(model_id)
            if active_model.product_id != product_id:
                raise ValueError(
                    f"Model '{model_id}' belongs to product '{active_model.product_id}', not '{product_id}'"
                )
        else:
            active_model = self.model_registry.get_active_model(product_id)
            if not active_model:
                models = self.model_registry.list_models(product_id)
                if not models:
                    return None
                active_model = models[-1]

        self.inference_engine.load_model(active_model.model_id, product_id=product_id)
        return self.inference_engine.generate_heatmap(image)
