"""
High-FPS Non-Blocking Live Vision Worker & Local MJPEG Stream Server.

Architecture for smooth 25-30 FPS live inspection without blocking Streamlit:
  1. Camera + HUD Loop: Reads frames at full camera speed (MJPG 640x480),
     draws the latest AI verdict/box/reticle HUD, and pushes JPEG bytes to
     an embedded local MJPEG HTTP stream (zero Streamlit WebSocket flicker).
  2. Async AI Thread: Downscales frames for sub-2ms contour detection and runs
     GPU inference on pre-resized inputs without ever stalling frame capture.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import threading
import time
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from core.detection_overlay import draw_detections
from live_inspect import draw_target_reticle

logger = logging.getLogger("inspection_platform.core.live_vision_worker")

ELONGATED_PRODUCT_IDS = {"ballpoint-pen", "pen", "leadbox"}


def _best_contour_box(
    contours: Any,
    min_area: float,
    max_area_limit: float,
    require_elongated: bool,
    inv_scale: float = 1.0,
) -> Optional[np.ndarray]:
    """Return rotated bounding box (scaled to original frame) for largest matching contour."""
    best_box = None
    max_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= min_area or area >= max_area_limit:
            continue
        rect = cv2.minAreaRect(contour)
        w, h = rect[1]
        if min(w, h) <= 0:
            continue
        aspect = max(w, h) / min(w, h)
        if require_elongated and aspect <= 1.5:
            continue
        if area > max_area:
            max_area = area
            pts = cv2.boxPoints(rect) * inv_scale
            best_box = np.int32(pts)
    return best_box


def detect_object_presence(
    frame: np.ndarray,
    product_id: str,
    min_area: int = 1000,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Fast foreground item detection running on a downscaled (~320px wide) copy
    with Difference-of-Gaussians fallback for textured/grid backgrounds (~1-2 ms).
    """
    h_img, w_img = frame.shape[:2]
    target_w = 320
    scale = min(1.0, target_w / max(w_img, 1))
    inv_scale = 1.0 / scale

    small_bgr = cv2.resize(frame, (int(w_img * scale), int(h_img * scale))) if scale < 1.0 else frame
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

    sh, sw = gray.shape[:2]
    scaled_min_area = min_area * (scale * scale)
    scaled_max_area = (sh * sw) * 0.70
    require_elongated = product_id in ELONGATED_PRODUCT_IDS

    # Primary: fast Canny edge detection on downscaled frame
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = _best_contour_box(contours, scaled_min_area, scaled_max_area, require_elongated, inv_scale)

    # Fallback: downscaled Difference-of-Gaussians ignores fine grids & lighting gradients
    if best_box is None:
        s_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        l_blur = cv2.GaussianBlur(gray, (31, 31), 0)
        dog = cv2.absdiff(s_blur, l_blur)
        _, mask = cv2.threshold(dog, 24, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        dog_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = _best_contour_box(dog_contours, scaled_min_area, scaled_max_area, require_elongated, inv_scale)

    return (best_box is not None), best_box


def format_product_verdict(product_id: str) -> Tuple[str, str]:
    """Return human-readable (GOOD_LABEL, BAD_LABEL) for the active product."""
    if product_id in ELONGATED_PRODUCT_IDS:
        return "CAPPED (GOOD)", "UNCAPPED (BAD)"
    if product_id == "rubber":
        return "HEXAGON (GOOD)", "ROUND (BAD)"
    return "PASS (GOOD)", "REJECT (BAD)"


class _MJPEGServer:
    """Lightweight loopback HTTP server streaming multipart/x-mixed-replace JPEGs."""

    def __init__(self, worker: LiveVisionWorker) -> None:
        self.worker = worker

        class Handler(BaseHTTPRequestHandler):
            def do_GET(req_self):  # noqa: N802
                if req_self.path.startswith("/stream.mjpg"):
                    req_self.send_response(200)
                    req_self.send_header("Cache-Control", "no-cache, private")
                    req_self.send_header("Pragma", "no-cache")
                    req_self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    req_self.end_headers()
                    last_seq = -1
                    try:
                        while not worker._stop_event.is_set():
                            jpeg, seq = worker.wait_for_frame(last_seq, timeout=0.25)
                            if jpeg is None or seq == last_seq:
                                continue
                            last_seq = seq
                            req_self.wfile.write(b"--frame\r\n")
                            req_self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            req_self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                            req_self.wfile.write(jpeg)
                            req_self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                else:
                    req_self.send_response(200)
                    req_self.send_header("Content-Type", "text/plain")
                    req_self.end_headers()
                    req_self.wfile.write(b"OK")

            def log_message(req_self, format, *args):
                return  # Silence per-request console noise

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass


class LiveVisionWorker:
    """Decoupled 30 FPS OpenCV capture/HUD thread + async GPU inference thread."""

    def __init__(
        self,
        app: Any,
        hw_ctrl: Any,
        trigger_event: threading.Event,
        product_id: str,
        model_id: str,
        cam_idx: int = -1,
        fps_target: int = 30,
        auto_log_db: bool = True,
        sort_mode: str = "ESP32 Triggered",
        inference_lock: Optional[threading.Lock] = None,
    ) -> None:
        self.app = app
        self.hw_ctrl = hw_ctrl
        self.trigger_event = trigger_event
        self.product_id = product_id
        self.model_id = model_id
        self.cam_idx = cam_idx
        self.fps_target = fps_target
        self.auto_log_db = auto_log_db
        self.sort_mode = sort_mode
        self._inference_lock = inference_lock or threading.Lock()

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._capture_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._mjpeg_server: Optional[_MJPEGServer] = None

        self.status: str = "STARTING"  # STARTING, RUNNING, CAMERA_ERROR, STOPPED
        self.stage_message: str = "Opening camera..."
        self.active_cam_idx: Optional[int] = None
        self.error_msg: Optional[str] = None
        self.stream_id: int = int(time.time() * 1000)

        # Shared buffers
        self._latest_raw_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

        # Latest AI overlay state (updated asynchronously by _ai_loop)
        self._ai_state: dict[str, Any] = {
            "verdict": "WARMING UP...",
            "detail": "Loading GPU model",
            "color": (0, 165, 255),
            "active_box": None,
            "detections": [],
            "last_sort_event": None,
        }
        self._latest_summary: dict[str, Any] = {
            "verdict": "INITIALIZING...",
            "detail": "Starting camera stream",
            "fps": 0.0,
            "last_sort_event": None,
            "stage": "Opening camera...",
        }

    @property
    def mjpeg_port(self) -> Optional[int]:
        return self._mjpeg_server.port if self._mjpeg_server else None

    def update_config(
        self,
        hw_ctrl: Any,
        product_id: str,
        model_id: str,
        fps_target: int,
        auto_log_db: bool,
        sort_mode: str,
    ) -> None:
        """Hot-update live worker settings without restarting the camera."""
        with self._state_lock:
            self.hw_ctrl = hw_ctrl
            self.product_id = product_id
            self.model_id = model_id
            self.fps_target = fps_target
            self.auto_log_db = auto_log_db
            self.sort_mode = sort_mode

    def set_hw_controller(self, hw_ctrl: Any) -> None:
        """Swap the active hardware controller cleanly while keeping capture running."""
        with self._state_lock:
            self.hw_ctrl = hw_ctrl

    def start(self) -> None:
        """Start MJPEG stream server, camera loop, and async AI loop."""
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self._stop_event.clear()
        with self._state_lock:
            self.status = "STARTING"
            self.error_msg = None
            self.stage_message = "Scanning & opening camera..."
        if self._mjpeg_server is None:
            try:
                self._mjpeg_server = _MJPEGServer(self)
            except OSError as exc:
                logger.warning("MJPEG server failed to bind (%s); falling back to snapshot mode.", exc)
                self._mjpeg_server = None
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

    def stop(self, timeout: float = 2.5) -> None:
        """Signal threads to exit, wake stream waiters, and close MJPEG server."""
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._ai_thread and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=timeout)
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=timeout)
        if self._mjpeg_server is not None:
            self._mjpeg_server.close()
            self._mjpeg_server = None
        with self._state_lock:
            self.status = "STOPPED"

    def is_running(self) -> bool:
        return bool(self._capture_thread and self._capture_thread.is_alive() and not self._stop_event.is_set())

    def wait_for_frame(self, last_seq: int, timeout: float = 0.25) -> tuple[Optional[bytes], int]:
        """Block briefly until a newer JPEG frame is published."""
        with self._frame_cond:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    def get_latest_snapshot(self) -> tuple[str, Optional[str], Optional[bytes], dict[str, Any]]:
        """Return (status, error_msg, latest_jpeg_bytes, summary_dict)."""
        with self._state_lock:
            return self.status, self.error_msg, self._latest_jpeg, dict(self._latest_summary)

    def _set_stage(self, msg: str) -> None:
        with self._state_lock:
            self.stage_message = msg
            self._latest_summary["stage"] = msg

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        """Open camera with MJPG 640x480 @ 30 FPS for maximum throughput on Windows USB cams."""
        indices = [0, 1, 2] if self.cam_idx < 0 else [self.cam_idx]
        mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        for idx in indices:
            if self._stop_event.is_set():
                return None
            for backend_name, backend in (("DSHOW", cv2.CAP_DSHOW), ("DEFAULT", None)):
                if self._stop_event.is_set():
                    return None
                self._set_stage(f"Trying camera index {idx} ({backend_name})...")
                logger.info("Trying camera index %d (%s)...", idx, backend_name)
                cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
                if not cap.isOpened():
                    cap.release()
                    continue

                # Force MJPG 640x480 @ 30 FPS to avoid slow uncompressed YUY2 throttling
                cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                got_frame = False
                for _ in range(10):
                    if self._stop_event.is_set():
                        cap.release()
                        return None
                    ret, frm = cap.read()
                    if ret and frm is not None and frm.size > 0:
                        got_frame = True
                        break
                    time.sleep(0.08)

                if got_frame:
                    self.active_cam_idx = idx
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)
                    logger.info(
                        "Camera %d (%s) opened: %dx%d @ %.1f FPS",
                        idx, backend_name, actual_w, actual_h, actual_fps,
                    )
                    return cap

                logger.warning("Camera %d (%s) opened but yielded no frames; releasing.", idx, backend_name)
                cap.release()
        return None

    def _ai_loop(self) -> None:
        """Asynchronous GPU inference thread so heavy ML work never drops camera FPS."""
        last_sort_time = 0.0
        item_latched = False
        last_infer_time = 0.0
        yolo_mode_cache: dict[str, str] = {}

        while not self._stop_event.is_set():
            with self._state_lock:
                raw_frame = self._latest_raw_bgr
                product_id = self.product_id
                model_id = self.model_id
                auto_log_db = self.auto_log_db
                sort_mode = self.sort_mode
                hw_ctrl = self.hw_ctrl
                last_sort_event = self._ai_state.get("last_sort_event")

            if raw_frame is None:
                time.sleep(0.02)
                continue

            hw_triggered = False
            if self.trigger_event.is_set():
                self.trigger_event.clear()
                hw_triggered = True
                # Brief settle so conveyor motion stops and capture loop publishes a crisp stationary frame
                time.sleep(0.06)
                with self._state_lock:
                    if self._latest_raw_bgr is not None:
                        raw_frame = self._latest_raw_bgr

            now = time.time()
            # Run inference immediately on hardware trigger, otherwise ~10 Hz (every 100ms)
            if not hw_triggered and (now - last_infer_time < 0.09):
                time.sleep(0.015)
                continue

            last_infer_time = now
            try:
                if model_id not in yolo_mode_cache:
                    info = self.app.model_registry.get_model(model_id)
                    yolo_mode_cache[model_id] = info.training_config.yolo_mode if info.model_type == "yolo" else ""
                yolo_mode = yolo_mode_cache[model_id]

                rec = None
                if yolo_mode:
                    # YOLO letterboxes internally, so it gets the full undistorted frame.
                    with self._inference_lock:
                        rec = self.app.inspection_engine.inspect_image(
                            product_id, cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB), model_id
                        )
                if yolo_mode == "item":
                    is_present, detected_box = rec.prediction.label != "NONE", None
                else:
                    is_present, detected_box = detect_object_presence(raw_frame, product_id)
                detections = rec.prediction.detections if yolo_mode else []
                if not is_present and not hw_triggered:
                    item_latched = False
                    with self._state_lock:
                        self._ai_state.update({
                            "verdict": "NO OBJECT DETECTED",
                            "detail": f"Place {product_id} in view",
                            "color": (0, 165, 255),
                            "active_box": None,
                            "detections": [],
                        })
                else:
                    if rec is None:
                        # Fast OpenCV resize to 256x256 before PIL/PyTorch cuts CPU preprocess latency
                        small_rgb = cv2.cvtColor(cv2.resize(raw_frame, (256, 256)), cv2.COLOR_BGR2RGB)
                        with self._inference_lock:
                            rec = self.app.inspection_engine.inspect_image(
                                product_id,
                                small_rgb,
                                model_id,
                                pass_threshold=0.65,
                                reject_threshold=0.65,
                            )

                    good_lbl, bad_lbl = format_product_verdict(product_id)

                    if rec.decision.value == "REVIEW" and not hw_triggered:
                        with self._state_lock:
                            self._ai_state.update({
                                "verdict": "ALIGN OBJECT",
                                "detail": f"Conf: {rec.prediction.confidence:.0%}",
                                "color": (0, 165, 255),
                                "active_box": None,
                                "detections": detections,
                            })
                    elif rec.decision.value == "PASS" or (
                        # A YOLO item below its cutoff is never passed on a trigger.
                        hw_triggered and not yolo_mode and rec.prediction.label == "GOOD"
                    ):
                        should_sort = hw_triggered or (
                            sort_mode == "Continuous Cooldown"
                            and not item_latched
                            and (now - last_sort_time > 3.5)
                        )
                        if should_sort and hw_ctrl is not None:
                            hw_ctrl.send_verdict("PASS", rec.prediction.confidence)
                            if auto_log_db:
                                self.app.inspection_logger.log_inspection(rec)
                            last_sort_time = now
                            item_latched = True
                            last_sort_event = f"{time.strftime('%H:%M:%S')} | {good_lbl} ({rec.prediction.confidence:.0%})"

                        with self._state_lock:
                            self._ai_state.update({
                                "verdict": good_lbl,
                                "detail": f"Conf: {rec.prediction.confidence:.0%}",
                                "color": (0, 220, 0),
                                "active_box": detected_box,
                                "detections": detections,
                                "last_sort_event": last_sort_event,
                            })
                    else:
                        # Triggered but unsure or empty: reject to be safe, without claiming a defect.
                        fail_lbl = bad_lbl if rec.decision.value == "REJECT" or not yolo_mode else "UNSURE - REJECTED"
                        should_sort = hw_triggered or (
                            sort_mode == "Continuous Cooldown"
                            and not item_latched
                            and (now - last_sort_time > 3.5)
                        )
                        if should_sort and hw_ctrl is not None:
                            hw_ctrl.send_verdict("FAIL", rec.prediction.defect_score)
                            if auto_log_db:
                                self.app.inspection_logger.log_inspection(rec)
                            last_sort_time = now
                            item_latched = True
                            last_sort_event = f"{time.strftime('%H:%M:%S')} | {fail_lbl} ({rec.prediction.defect_score:.0%})"

                        with self._state_lock:
                            self._ai_state.update({
                                "verdict": fail_lbl,
                                "detail": f"Defect: {rec.prediction.defect_score:.0%}",
                                "color": (0, 0, 240),
                                "active_box": detected_box,
                                "detections": detections,
                                "last_sort_event": last_sort_event,
                            })
            except Exception as exc:
                logger.warning("Async AI inference error: %s", exc)
                with self._state_lock:
                    self._ai_state.update({
                        "verdict": "INSPECT ERROR",
                        "detail": str(exc)[:32],
                        "color": (0, 165, 255),
                    })

    def _capture_loop(self) -> None:
        cap = self._open_camera()
        if cap is None:
            cam_desc = "indices 0, 1, 2" if self.cam_idx < 0 else f"index {self.cam_idx}"
            with self._state_lock:
                self.status = "CAMERA_ERROR"
                self.error_msg = (
                    f"Could not read video frames from camera ({cam_desc}). "
                    "Make sure your USB webcam is plugged in, browser webcam capture in Tab 1/3 is off, "
                    "and no other app is holding the webcam."
                )
            logger.error("LiveVisionWorker failed to acquire camera (%s).", cam_desc)
            return

        with self._state_lock:
            self.status = "RUNNING"
            self.error_msg = None
            self.stage_message = f"Streaming from camera {self.active_cam_idx}"

        # Launch async AI thread once camera is open
        self._ai_thread = threading.Thread(target=self._ai_loop, daemon=True)
        self._ai_thread.start()

        consecutive_failures = 0
        prev_time = time.time()
        fps = 0.0

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 60:
                        with self._state_lock:
                            self.status = "CAMERA_ERROR"
                            self.error_msg = f"Camera {self.active_cam_idx} stopped delivering frames."
                        logger.error("Camera %s stopped delivering frames.", self.active_cam_idx)
                        break
                    time.sleep(0.01)
                    continue

                consecutive_failures = 0
                now = time.time()
                inst_fps = 1.0 / max(now - prev_time, 0.001)
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)
                prev_time = now

                # Snapshot current config & AI overlay state (zero blocking)
                with self._state_lock:
                    self._latest_raw_bgr = frame
                    product_id = self.product_id
                    fps_target = self.fps_target
                    hw_ctrl = self.hw_ctrl
                    ai_snapshot = dict(self._ai_state)

                verdict = ai_snapshot["verdict"]
                verdict_detail = ai_snapshot["detail"]
                color = ai_snapshot["color"]
                active_box = ai_snapshot["active_box"]
                last_sort_event = ai_snapshot["last_sort_event"]

                # Draw machine-vision HUD directly onto display frame
                hud = frame.copy()
                h, w = hud.shape[:2]
                rw, rh = int(w * 0.65), int(h * 0.55)
                rx1, ry1 = (w - rw) // 2, (h - rh) // 2
                rx2, ry2 = rx1 + rw, ry1 + rh
                detections = ai_snapshot["detections"]
                reticle_label = "INSPECTION ZONE" if active_box is None and not detections else "OBJECT TRACKED"
                draw_target_reticle(hud, rx1, ry1, rx2, ry2, color, reticle_label)

                if active_box is not None:
                    cv2.drawContours(hud, [active_box], 0, color, 2)
                draw_detections(hud, detections)

                hud_h = 64
                overlay = hud.copy()
                cv2.rectangle(overlay, (0, 0), (w, hud_h), (25, 25, 25), -1)
                cv2.rectangle(overlay, (0, h - 32), (w, h), (25, 25, 25), -1)
                cv2.addWeighted(overlay, 0.7, hud, 0.3, 0, hud)

                font_scale = 0.9 if w <= 720 else 1.15
                (v_w, _), _ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                cv2.putText(hud, verdict, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)
                detail_x = min(16 + v_w + 14, max(16, w - 210))
                cv2.putText(hud, verdict_detail, (detail_x, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
                cv2.putText(hud, f"{fps:.0f} FPS", (w - 95, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)

                if hw_ctrl:
                    esp_tag = f"ESP32: {hw_ctrl.active_port or ('SIM' if hw_ctrl.simulate else 'OFFLINE')}"
                    conv_state = hw_ctrl.metrics.get("conveyor_state", "SLEEP")
                else:
                    esp_tag = "ESP32: NONE"
                    conv_state = "IDLE"

                footer_text = f"[{product_id.upper()}] | Cam {self.active_cam_idx} | {esp_tag} | State: {conv_state}"
                cv2.putText(hud, footer_text, (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

                if w > 960:
                    hud = cv2.resize(hud, (960, int(h * 960.0 / w)))
                ok, buf = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    jpeg_bytes = buf.tobytes()
                    with self._state_lock:
                        self._latest_jpeg = jpeg_bytes
                        self._latest_summary = {
                            "verdict": verdict,
                            "detail": verdict_detail,
                            "fps": fps,
                            "last_sort_event": last_sort_event,
                            "stage": f"Streaming from camera {self.active_cam_idx}",
                        }
                    with self._frame_cond:
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

                # Let physical camera hardware pace at >=30 FPS; only throttle when fps_target < 30
                if fps_target < 30:
                    elapsed = time.time() - now
                    sleep_for = (1.0 / max(fps_target, 1)) - elapsed
                    if sleep_for >= 0.015:
                        time.sleep(sleep_for)
        finally:
            self._stop_event.set()
            with self._frame_cond:
                self._frame_cond.notify_all()
            cap.release()
            with self._state_lock:
                if self.status != "CAMERA_ERROR":
                    self.status = "STOPPED"
