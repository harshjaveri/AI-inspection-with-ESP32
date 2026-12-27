"""Draw YOLO boxes on frames (shared by the live view, dashboard and CLIs)."""

from __future__ import annotations

import cv2
import numpy as np

from models.data_models import Detection


def draw_detections(frame: np.ndarray, detections: list[Detection], min_conf: float = 0.25) -> np.ndarray:
    """Draw labelled boxes in place on a BGR frame and return it."""
    thick = max(2, round(min(frame.shape[:2]) / 300))
    scale = thick * 0.28
    for det in detections:
        if det.confidence < min_conf:
            continue
        color = (0, 0, 240) if det.is_defect else (0, 200, 0)
        x1, y1, x2, y2 = (int(v) for v in det.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        text = f"{det.label} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = y1 - th - 8 if y1 - th - 8 >= 0 else y1
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
