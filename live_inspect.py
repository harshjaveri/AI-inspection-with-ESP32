"""
Face-Mask Style Standalone Visual Inspection with OpenCV.
Features:
- Pen Presence Detection: Distinguishes whether a pen is present or not.
- Automatic Quality Classification: CAPPED (GOOD) vs UNCAPPED (BAD).
- Target Reticle & Visual Bounding Box: Professional machine-vision overlay.
- Real-time zero-lag GPU inference on NVIDIA RTX 3050 CUDA.

Usage:
  run_live.bat                      # Via batch file
  python live_inspect.py            # Live camera stream
  python live_inspect.py <img_path> # Single image inspection
"""

import sys
import time
from pathlib import Path
import cv2
import numpy as np

import logging
import threading
from typing import Optional
logging.getLogger().setLevel(logging.WARNING)

from app_factory import create_app
from core.detection_overlay import draw_detections
from core.hardware_controller import HardwareController


def detect_pen_presence(frame: np.ndarray, min_area: int = 1000):
    """
    Check if a pen-like object (elongated contour) is present in the frame.
    
    Returns:
        (is_present: bool, best_box: np.ndarray or None)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    max_area = 0
    is_present = False

    for c in contours:
        area = cv2.contourArea(c)
        if area > min_area:
            rect = cv2.minAreaRect(c)
            (w, h) = rect[1]
            if min(w, h) > 0:
                aspect = max(w, h) / min(w, h)
                # Pens have an elongated aspect ratio (length >> width)
                if aspect > 1.8 and area > max_area:
                    max_area = area
                    best_box = cv2.boxPoints(rect)
                    best_box = np.int32(best_box)
                    is_present = True

    return is_present, best_box


def draw_target_reticle(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple, label: str = ""):
    """Draw industrial machine-vision corner brackets and guide label."""
    line_len = 35
    thickness = 2
    
    # Corners
    cv2.line(frame, (x1, y1), (x1 + line_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + line_len), color, thickness)
    cv2.line(frame, (x2, y1), (x2 - line_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + line_len), color, thickness)
    cv2.line(frame, (x1, y2), (x1 + line_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - line_len), color, thickness)
    cv2.line(frame, (x2, y2), (x2 - line_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - line_len), color, thickness)

    if label:
        cv2.putText(frame, label, (x1 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def inspect_frame(app, frame: np.ndarray, product_id: str, model_id: str, **thresholds):
    """
    Locate and classify the product in a BGR frame.

    YOLO item models find the product themselves; every other model relies on
    contour detection for presence. Thresholds apply to non-YOLO models only.

    Returns:
        (is_present, contour_box or None, InspectionRecord)
    """
    model = app.model_registry.get_model(model_id)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if model.model_type == "yolo":
        rec = app.inspection_engine.inspect_image(product_id, rgb, model_id)
        if model.training_config.yolo_mode == "item":
            return rec.prediction.label != "NONE", None, rec
        return detect_pen_presence(frame)[0], None, rec
    is_present, box = detect_pen_presence(frame)
    rec = app.inspection_engine.inspect_image(product_id, rgb, model_id, **thresholds) if is_present else None
    return is_present, box, rec


def run_single_image(app, img_path: str, product_id: str, model_id: str, hw_controller: Optional[HardwareController] = None):
    """Inspect a single image and display result."""
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Error: Could not read image '{img_path}'")
        sys.exit(1)

    print(f"Inspecting '{img_path}' with model '{model_id}'...")
    
    is_present, best_box, rec = inspect_frame(app, frame, product_id, model_id)

    if not is_present or rec.decision.value == "REVIEW":
        verdict = "NO PEN DETECTED"
        color = (0, 165, 255)
        detail = "No pen identified in image or low confidence"
    elif rec.decision.value == "PASS":
        verdict = "CAPPED (GOOD)"
        color = (0, 220, 0)
        detail = f"Confidence: {rec.prediction.confidence:.1%}"
    else:
        verdict = "UNCAPPED (BAD)"
        color = (0, 0, 230)
        detail = f"Defect Score: {rec.prediction.defect_score:.1%}"

    if hw_controller and hw_controller.is_connected and rec is not None:
        if rec.decision.value == "PASS":
            hw_controller.send_verdict("PASS", rec.prediction.confidence)
        elif rec.decision.value == "REJECT":
            hw_controller.send_verdict("FAIL", rec.prediction.defect_score)

    # Draw result card on frame
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (min(w - 20, 560), 120), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    if rec is not None and rec.prediction.detections:
        draw_detections(frame, rec.prediction.detections)
    if best_box is not None and is_present and rec.decision.value != "REVIEW":
        cv2.drawContours(frame, [best_box], 0, color, 2)

    cv2.putText(frame, verdict, (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
    cv2.putText(frame, detail, (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, "Press any key to close", (40, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    print(f"\nResult: {verdict} | {detail}")
    cv2.imshow("Visual Inspection Result", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def open_camera():
    """Robust camera connection with multiple backends and index scanning."""
    for idx in [0, 1]:
        # Try DirectShow first on Windows
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
        
        # Fall back to default backend
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def run_live_stream(app, product_id: str, model_id: str, hw_controller: Optional[HardwareController] = None):
    """Run native OpenCV camera loop with zero lag and pen presence detection."""
    print("\n" + "=" * 50)
    print("  INITIALIZING CAMERA...")
    print("=" * 50)

    # Setup hardware trigger callback
    hw_trigger_event = threading.Event()
    if hw_controller:
        hw_controller.on_trigger_callback = lambda: hw_trigger_event.set()
        hw_mode = "SIMULATION" if hw_controller.simulate else hw_controller.active_port
        print(f"Hardware Sorting Controller connected: [{hw_mode}]")

    cap = open_camera()
    if cap is None:
        print("\nERROR: Could not open webcam.")
        print("Please check that your webcam is plugged in and not in use by another app.")
        input("Press Enter to exit...")
        sys.exit(1)

    print("Camera connected successfully!")
    print("\nControls:")
    print("  [S]  Snap and save photo")
    print("  [Q]  Quit")
    if hw_controller and hw_controller.is_connected:
        print("  [T]  Test-trigger ESP32 inspection cycle")
    print("=" * 50 + "\n")

    # Warm-up inference on a dummy frame so first inspection is instant
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    try:
        app.inspection_engine.inspect_image(product_id, dummy, model_id)
    except Exception:
        pass

    frame_count = 0
    verdict = "SEARCHING FOR PEN..."
    verdict_detail = "Align pen in frame"
    last_printed_verdict = ""
    color = (0, 165, 255)  # Amber
    active_box = None
    detections = []
    snap_feedback = ""
    snap_timer = 0
    prev_time = time.time()
    fps = 0.0

    cv2.namedWindow("Live Visual Inspection", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame_count += 1
        raw_frame = frame.copy()  # HUD is drawn on `frame`; training samples must stay clean
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 0.001))
        prev_time = now

        force_inspect = hw_trigger_event.is_set()
        if force_inspect:
            hw_trigger_event.clear()

        # Inspect every 3rd frame to ensure 30+ FPS video smoothness, or immediately upon IR sensor trigger
        if force_inspect or frame_count % 3 == 0:
            try:
                # Use calibrated thresholds (0.65) for robust cross-brand pen generalization
                is_present, detected_box, rec = inspect_frame(
                    app, frame, product_id, model_id, pass_threshold=0.65, reject_threshold=0.65
                )
                detections = (rec.prediction.detections or []) if is_present else []

                if not is_present:
                    verdict = "NO PEN DETECTED"
                    verdict_detail = "Place pen in camera view"
                    color = (0, 165, 255)  # Industrial Amber
                    active_box = None
                else:
                    if rec.decision.value == "REVIEW":
                        verdict = "NO PEN DETECTED"
                        verdict_detail = "Align pen clearly with camera"
                        color = (0, 165, 255)  # Amber
                        active_box = None
                    elif rec.decision.value == "PASS":
                        verdict = "CAPPED (GOOD)"
                        verdict_detail = f"Confidence: {rec.prediction.confidence:.0%}"
                        color = (0, 220, 0)  # Bright Green
                        active_box = detected_box
                    else:
                        verdict = "UNCAPPED (BAD)"
                        verdict_detail = f"Defect: {rec.prediction.defect_score:.0%}"
                        color = (0, 0, 240)  # Bright Red
                        active_box = detected_box

                if verdict != last_printed_verdict or force_inspect:
                    print(f"[{time.strftime('%H:%M:%S')}] Status: {verdict} | {verdict_detail}")
                    last_printed_verdict = verdict

                    # Signal ESP32 sorting gate
                    if hw_controller and hw_controller.is_connected:
                        if "CAPPED (GOOD)" in verdict:
                            hw_controller.send_verdict("PASS", rec.prediction.confidence)
                        elif "UNCAPPED (BAD)" in verdict:
                            hw_controller.send_verdict("FAIL", rec.prediction.defect_score)

            except Exception as e:
                verdict = "ERROR"
                verdict_detail = str(e)[:30]
                color = (0, 165, 255)
                active_box = None
                detections = []

        h, w = frame.shape[:2]

        # Draw inspection target reticle in center 65% of frame
        rw, rh = int(w * 0.65), int(h * 0.55)
        rx1, ry1 = (w - rw) // 2, (h - rh) // 2
        rx2, ry2 = rx1 + rw, ry1 + rh
        reticle_label = "INSPECTION ZONE" if verdict == "NO PEN DETECTED" else "PEN TRACKED"
        draw_target_reticle(frame, rx1, ry1, rx2, ry2, color, reticle_label)

        # Draw contour tracking polygon around detected pen
        if active_box is not None:
            cv2.drawContours(frame, [active_box], 0, color, 2)
        draw_detections(frame, detections)

        # Draw semi-transparent header HUD
        hud_h = 75
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_h), (25, 25, 25), -1)
        cv2.rectangle(overlay, (0, h - 35), (w, h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Header: Verdict badge + details + FPS (dynamic offset prevents text collision)
        font_scale = 1.15
        (v_w, _), _ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 3)
        cv2.putText(frame, verdict, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3, cv2.LINE_AA)
        detail_x = 20 + v_w + 18
        cv2.putText(frame, verdict_detail, (detail_x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{fps:.0f} FPS", (w - 110, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 160), 1, cv2.LINE_AA)

        # Footer: Instructions / Snap feedback / ESP32 status
        if snap_timer > 0:
            snap_timer -= 1
            cv2.putText(frame, snap_feedback, (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        else:
            esp_tag = f" | [ESP32: {hw_controller.active_port or 'SIM'}]" if hw_controller and hw_controller.is_connected else ""
            cv2.putText(frame, f"[G] +Good  |  [B] +Bad  |  [S] Photo  |  [Q] Quit{esp_tag}", (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("Live Visual Inspection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
            break
        elif key == ord('t') or key == ord('T'):  # Manual test trigger
            if hw_controller:
                hw_trigger_event.set()
                print("Manual hardware trigger activated.")
        elif key == ord('g') or key == ord('G'):  # Add new GOOD brand sample
            good_dir = Path("data/products") / product_id / "good"
            good_dir.mkdir(parents=True, exist_ok=True)
            fname = f"sample_user_good_{int(time.time()*1000)}.png"
            cv2.imwrite(str(good_dir / fname), raw_frame)
            snap_feedback = f"+GOOD SAMPLE SAVED: {fname}"
            snap_timer = 50
            print(f"Added new GOOD (Capped) training sample: {fname}")
        elif key == ord('b') or key == ord('B'):  # Add new BAD brand sample
            bad_dir = Path("data/products") / product_id / "bad"
            bad_dir.mkdir(parents=True, exist_ok=True)
            fname = f"sample_user_bad_{int(time.time()*1000)}.png"
            cv2.imwrite(str(bad_dir / fname), raw_frame)
            snap_feedback = f"+BAD SAMPLE SAVED: {fname}"
            snap_timer = 50
            print(f"Added new BAD (Uncapped) training sample: {fname}")
        elif key == ord('s') or key == ord('S'):  # Snap photo
            snap_name = f"capture_{int(time.time())}.jpg"
            cv2.imwrite(snap_name, frame)
            snap_feedback = f"SAVED: {snap_name}"
            snap_timer = 40  # Display feedback for ~40 frames
            print(f"Captured and saved: {snap_name}")

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed cleanly.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Live camera or single image visual inspection.")
    parser.add_argument("--product", type=str, default=None, help="Product ID (e.g. ballpoint-pen).")
    parser.add_argument("--model", type=str, default=None, help="Model ID (default: newest YOLO, else newest classifier).")
    parser.add_argument("--esp32", action="store_true", help="Enable ESP32 hardware sorting controller.")
    parser.add_argument("--port", type=str, default=None, help="ESP32 COM port (e.g. COM3).")
    parser.add_argument("--simulate-esp32", action="store_true", help="Run ESP32 sorting in simulation mode.")
    parser.add_argument("image", nargs="?", default=None, help="Optional image path to inspect.")
    args, _ = parser.parse_known_args()

    app = create_app()

    # Determine product to use
    product_id = args.product
    if not product_id:
        # Auto-detect: prefer ballpoint-pen if trained models exist, else check all products
        candidate_ids = ["ballpoint-pen"]
        for cid in candidate_ids:
            if app.model_registry.list_models(cid):
                product_id = cid
                break
        if not product_id:
            for p in app.product_manager.list_products():
                if app.model_registry.list_models(p.product_id):
                    product_id = p.product_id
                    break
        if not product_id:
            product_id = "ballpoint-pen"

    models = app.model_registry.list_models(product_id)
    if not models:
        print(f"Error: No trained models found for product '{product_id}'")
        print("Please train a model first, for example:")
        print(f"  python -m scripts.train_cli --product {product_id} --epochs 5")
        sys.exit(1)

    # list_models is newest first
    model_id = args.model
    if model_id and model_id not in {m.model_id for m in models}:
        print(f"Error: '{model_id}' is not a model of '{product_id}'. Available: {', '.join(m.model_id for m in models)}")
        sys.exit(1)
    if not model_id:
        rank = {"yolo": 0, "classifier": 1}
        model_id = min(models, key=lambda m: rank.get(m.model_type, 2)).model_id
    print(f"Loaded Product: '{product_id}' | Model: '{model_id}'")

    # Connect ESP32 Hardware Controller if requested
    hw_controller = None
    if args.esp32 or args.port or args.simulate_esp32:
        hw_controller = HardwareController(
            port=args.port,
            simulate=args.simulate_esp32
        )
        hw_controller.connect()

    try:
        # If single image passed as argument
        target_img = args.image or (sys.argv[1] if len(sys.argv) > 1 and Path(sys.argv[1]).is_file() else None)
        if target_img and Path(target_img).is_file():
            run_single_image(app, str(target_img), product_id, model_id, hw_controller=hw_controller)
        else:
            run_live_stream(app, product_id, model_id, hw_controller=hw_controller)
    finally:
        if hw_controller:
            hw_controller.disconnect()


if __name__ == "__main__":
    main()
