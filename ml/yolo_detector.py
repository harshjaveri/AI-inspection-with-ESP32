"""
YOLO Inspector — object-detection model for visual quality control.

Two modes, inferred from the class names stored inside the checkpoint:

- "item":   classes are ["good", "bad"]. YOLO finds each product and says which
            it is. Trains from plain GOOD/BAD folders (boxes are auto-labelled).
- "defect": every class is a defect type ("crack", "rust"...). YOLO finds the
            defects themselves. Needs hand-drawn boxes on the BAD images.

YOLO confidences are independent per box, NOT a softmax over GOOD/BAD, so the
two values in PredictionResult.probabilities do not have to sum to 1.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from config.logging_config import get_logger
from ml.base_model import BaseInspectionModel
from models.data_models import Detection, PredictionResult

logger = get_logger(__name__)

ITEM_CLASSES = ["good", "bad"]
SCORE_FLOOR = 0.05     # weakest box YOLO is asked to return
ITEM_MIN_CONF = 0.25   # weakest box treated as a real product in item mode


def _import_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO support needs ultralytics: pip install ultralytics") from exc
    return YOLO


def decision_cutoffs(mode: str, threshold: float) -> tuple[float, float]:
    """
    (pass_threshold, reject_threshold) for the DecisionEngine.

    Item mode:   a product needs `threshold` confidence either way, else REVIEW.
    Defect mode: one defect box at or above `threshold` rejects, otherwise PASS.
    """
    if mode == "defect":
        return 1.0 - threshold + 1e-6, threshold
    return threshold, threshold


def summarize_detections(detections: list[Detection], mode: str) -> PredictionResult:
    """
    Collapse a frame's boxes into one GOOD/BAD prediction.

    Item mode:   any BAD product decides the frame; otherwise the least certain
                 GOOD product does. No product -> label "NONE", both scores 0,
                 which the DecisionEngine turns into REVIEW (never PASS).
    Defect mode: the strongest defect box is the defect score.
    """
    if mode == "item":
        dets = [d for d in detections if d.confidence >= ITEM_MIN_CONF]
        bad = [d.confidence for d in dets if d.is_defect]
        good = [d.confidence for d in dets if not d.is_defect]
        if bad:
            label, good_p, bad_p = "BAD", 0.0, max(bad)
        elif good:
            label, good_p, bad_p = "GOOD", min(good), 0.0
        else:
            label, good_p, bad_p = "NONE", 0.0, 0.0
        confidence = max(good_p, bad_p)
    else:
        dets = detections
        bad_p = max((d.confidence for d in dets), default=0.0)
        # Boxes under SCORE_FLOOR are never returned, so "nothing found" only
        # proves the defect score is below the floor.
        good_p = 1.0 - max(bad_p, SCORE_FLOOR)
        label = "BAD" if bad_p >= 0.5 else "GOOD"
        confidence = bad_p if label == "BAD" else good_p

    return PredictionResult(
        label=label,
        confidence=round(confidence, 4),
        probabilities={"GOOD": round(good_p, 4), "BAD": round(bad_p, 4)},
        detections=sorted(dets, key=lambda d: -d.confidence),
    )


class YoloInspector(BaseInspectionModel):
    """Wraps an Ultralytics YOLO checkpoint behind the platform's model interface."""

    def __init__(self, model, image_size: int = 640, device: str = "cpu") -> None:
        self.model = model
        self.image_size = image_size
        self.device = device
        self.class_names = {int(i): str(n) for i, n in model.names.items()}
        is_item = {n.lower() for n in self.class_names.values()} == set(ITEM_CLASSES)
        self.mode = "item" if is_item else "defect"

    @property
    def model_type(self) -> str:
        return "yolo"

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path, image_size: int = 640, device: str = "cpu"
    ) -> YoloInspector:
        path = Path(checkpoint_path)
        if not path.is_file():
            # Ultralytics would otherwise try to download a file of this name.
            raise FileNotFoundError(f"YOLO checkpoint not found: {path}")
        inspector = cls(_import_yolo()(str(path), task="detect"), image_size, device)
        logger.info("Loaded YOLO %s model from %s on %s", inspector.mode, path, device)
        return inspector

    def detect(self, pil_image: Image.Image) -> list[Detection]:
        """Return every box above SCORE_FLOOR, in pixels of the EXIF-upright image."""
        result = self.model.predict(
            ImageOps.exif_transpose(pil_image).convert("RGB"),
            imgsz=self.image_size,
            conf=SCORE_FLOOR,
            iou=0.5,
            agnostic_nms=self.mode == "item",  # one product cannot be both good and bad
            device=self.device,
            verbose=False,
        )[0]
        detections = []
        for xyxy, conf, cls_idx in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            name = self.class_names[int(cls_idx)]
            detections.append(Detection(
                label=name,
                confidence=round(float(conf), 4),
                box=tuple(round(float(v), 1) for v in xyxy),
                is_defect=self.mode == "defect" or name.lower() == "bad",
            ))
        return detections

    def predict_image(self, pil_image: Image.Image) -> PredictionResult:
        return summarize_detections(self.detect(pil_image), self.mode)
