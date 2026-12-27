"""
Inference Engine — Load a trained model and run prediction on new images.

This is the runtime prediction module used during actual inspection.
It caches the loaded model to avoid reloading on every call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from config.logging_config import get_logger
from core.model_registry import ModelRegistry
from core.prediction_processor import PredictionProcessor
from ml.base_model import BaseInspectionModel
from ml.classifier import BinaryClassifier
from ml.transforms import get_inference_transforms
from ml.utils import select_device
from models.data_models import ModelInfo, PredictionResult, TrainingConfig

logger = get_logger(__name__)


class InferenceEngine:
    """
    Loads a trained model and runs inference on new images.
    Caches the loaded model to avoid reloading on every call.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        device: str = "auto",
    ) -> None:
        self.model_registry = model_registry
        self.device = select_device(device)

        # Cached state
        self._model: Optional[BinaryClassifier] = None
        self._model_id: Optional[str] = None
        self._model_info: Optional[ModelInfo] = None
        self._transforms = None
        self._processor = PredictionProcessor()

    def load_model(self, model_id: str, product_id: str | None = None) -> None:
        """
        Load a model into memory for inference.

        If the same model is already loaded, this is a no-op.
        """
        if self._model_id == model_id and self._model is not None:
            if product_id is not None and self._model_info and self._model_info.product_id != product_id:
                raise ValueError(
                    f"Loaded model '{model_id}' belongs to product '{self._model_info.product_id}', "
                    f"not '{product_id}'"
                )
            logger.debug("Model '%s' already loaded", model_id)
            return

        # Get model info
        model_info = self.model_registry.get_model(model_id)
        if product_id is not None and model_info.product_id != product_id:
            raise ValueError(
                f"Model '{model_id}' belongs to product '{model_info.product_id}', "
                f"not '{product_id}'"
            )

        config = model_info.training_config or TrainingConfig()

        if model_info.model_path is None or not Path(model_info.model_path).exists():
            raise FileNotFoundError(
                f"Model file for '{model_id}' not found at {model_info.model_path}"
            )

        # Load the model with safety checks for corrupted files
        try:
            m_type = getattr(model_info, "model_type", "classifier")
            if m_type == "anomaly":
                from ml.anomaly_detector import PatchAnomalyDetector
                self._model = PatchAnomalyDetector.from_checkpoint(
                    checkpoint_path=model_info.model_path,
                    device=self.device,
                )
            elif m_type == "yolo":
                from ml.yolo_detector import YoloInspector
                self._model = YoloInspector.from_checkpoint(
                    checkpoint_path=model_info.model_path,
                    image_size=config.image_size,
                    device=self.device,
                )
            else:
                try:
                    self._model = BinaryClassifier.from_checkpoint(
                        checkpoint_path=model_info.model_path,
                        backbone=config.backbone,
                        num_classes=2,
                        device=self.device,
                    )
                    self._model.eval()
                except Exception as ex:
                    # Check if checkpoint is actually an anomaly detector
                    try:
                        from ml.anomaly_detector import PatchAnomalyDetector
                        self._model = PatchAnomalyDetector.from_checkpoint(
                            checkpoint_path=model_info.model_path,
                            device=self.device,
                        )
                        model_info.model_type = "anomaly"
                    except Exception:
                        raise ex
        except Exception as e:
            logger.error("Failed to load model checkpoint '%s': %s", model_info.model_path, e)
            raise RuntimeError(
                f"Failed to load model checkpoint for '{model_id}' (possibly corrupted or incompatible): {e}"
            ) from e

        # Set up transforms
        self._transforms = get_inference_transforms(config.image_size)

        # Update processor class names based on ImageFolder ordering
        # ImageFolder sorts alphabetically: bad → 0, good → 1
        self._processor = PredictionProcessor(class_names=["BAD", "GOOD"])

        self._model_id = model_id
        self._model_info = model_info

        logger.info("Loaded model '%s' (type: %s) for inference on %s", model_id, getattr(model_info, "model_type", "classifier"), self.device)

    def predict(self, image: Path | np.ndarray | Image.Image) -> PredictionResult:
        """
        Run inference on a single image.

        Args:
            image: File path, numpy array, or PIL Image.

        Returns:
            PredictionResult with label, confidence, and probabilities.

        Raises:
            RuntimeError: If no model is loaded.
            ValueError: If the image cannot be read or is invalid.
        """
        if self._model is None:
            raise RuntimeError(
                "No model loaded. Call load_model() first."
            )

        # Anomaly detector and YOLO do their own pre/post-processing
        if isinstance(self._model, BaseInspectionModel):
            pil_image = self._to_pil(image)
            return self._model.predict_image(pil_image)

        # Handle binary classifier
        tensor = self._preprocess(image)
        tensor = tensor.unsqueeze(0).to(self.device)  # add batch dimension

        # Run inference
        try:
            with torch.no_grad():
                output = self._model(tensor)
        except Exception as e:
            logger.error("Inference execution failed: %s", e)
            raise RuntimeError(f"Inference execution failed on tensor: {e}") from e

        # Process raw output
        result = self._processor.process(output.squeeze(0))

        logger.debug(
            "Prediction: %s (%.2f%%) — probs=%s",
            result.label, result.confidence * 100, result.probabilities,
        )
        return result

    def generate_heatmap(self, image: Path | np.ndarray | Image.Image) -> Optional[np.ndarray]:
        """Generate anomaly heatmap if model is an anomaly detector."""
        from ml.anomaly_detector import PatchAnomalyDetector
        if isinstance(self._model, PatchAnomalyDetector):
            pil_image = self._to_pil(image)
            return self._model.generate_heatmap(pil_image)
        return None

    def _to_pil(self, image: Path | np.ndarray | Image.Image) -> Image.Image:
        """Helper to convert any supported image input into a verified PIL RGB Image."""
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            try:
                with Image.open(path) as img:
                    img.verify()
                return Image.open(path).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to read image file '{path}': {e}") from e
        elif isinstance(image, np.ndarray):
            if image.size == 0 or len(image.shape) < 2:
                raise ValueError(f"Invalid or empty numpy array image (shape {image.shape})")
            try:
                return Image.fromarray(image).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to convert numpy array to image: {e}") from e
        elif isinstance(image, Image.Image):
            try:
                return image.convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to convert PIL Image: {e}") from e
        else:
            raise TypeError(f"Unsupported image type: {type(image)}. Expected Path, ndarray, or PIL Image.")

    def predict_batch(self, images: list[Path]) -> list[PredictionResult]:
        """
        Run inference on multiple images.

        Args:
            images: List of image file paths.

        Returns:
            List of PredictionResults (same order as input).
        """
        return [self.predict(img) for img in images]

    @property
    def is_loaded(self) -> bool:
        """Whether a model is currently loaded."""
        return self._model is not None

    @property
    def current_model_id(self) -> Optional[str]:
        """ID of the currently loaded model."""
        return self._model_id

    @property
    def current_model_info(self) -> Optional[ModelInfo]:
        """Full info of the currently loaded model."""
        return self._model_info

    def _preprocess(self, image: Path | np.ndarray | Image.Image) -> torch.Tensor:
        """Convert various image inputs to a preprocessed tensor with strict validation."""
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            try:
                with Image.open(path) as img:
                    img.verify()
                pil_image = Image.open(path).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to read image file '{path}': {e}") from e
        elif isinstance(image, np.ndarray):
            if image.size == 0 or len(image.shape) < 2:
                raise ValueError(f"Invalid or empty numpy array image (shape {image.shape})")
            try:
                pil_image = Image.fromarray(image).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to convert numpy array to image: {e}") from e
        elif isinstance(image, Image.Image):
            try:
                pil_image = image.convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to convert PIL Image to RGB: {e}") from e
        else:
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                f"Expected Path, ndarray, or PIL Image."
            )

        if self._transforms is None:
            raise RuntimeError("Transforms not initialized. Model must be loaded first.")

        return self._transforms(pil_image)

    def unload_model(self) -> None:
        """Unload the current model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_id = None
            self._model_info = None
            self._transforms = None
            torch.cuda.empty_cache()  # free GPU memory if applicable
            logger.info("Model unloaded")
