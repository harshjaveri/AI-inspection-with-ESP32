"""Section 4: Live Conveyor Inspection & Hardware Control."""

from __future__ import annotations

import html
import time
import uuid
from typing import Optional
import streamlit as st

from core.hardware_controller import HardwareController, find_esp32_port, list_available_ports
from core.live_vision_worker import LiveVisionWorker
from models.data_models import ModelInfo
from models.enums import ModelStatus
from ui.components import badge_html, render_section_heading
from ui.state import get_inference_lock, get_shared_hardware_hub


def _render_live_telemetry(hw_ctrl: HardwareController) -> None:
    """Render live conveyor FSM steps and sorting yield summary."""
    m = hw_ctrl.metrics
    conveyor_st = m.get("conveyor_state", "SLEEP")
    steps = [
        ("SLEEP", "1. Standby"),
        ("FEEDING", "2. Feeding (IR-1)"),
        ("INSPECTING", "3. Inspect (IR-2)"),
        ("SORTING", "4. Sorting (3.0s)"),
    ]
    step_html = "".join(
        f'<div class="vi-fsm-step {"active" if k == conveyor_st else ""}">{html.escape(label)}</div>'
        for k, label in steps
    )

    mode_lbl = "SIMULATION" if hw_ctrl.simulate else (hw_ctrl.active_port or "DISCONNECTED")
    mode_tone = "warning" if hw_ctrl.simulate else ("success" if hw_ctrl.is_connected else "error")

    total_sort = m.get("total", 0)
    pass_sort = m.get("pass", 0)
    fail_sort = m.get("reject", 0)
    yield_rate = (pass_sort / total_sort * 100) if total_sort > 0 else 100.0

    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.5rem;margin-top:0.4rem;">
            <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                {badge_html(f"Port: {mode_lbl}", mode_tone)}
                {badge_html(f"State: {conveyor_st}", "indigo")}
            </div>
            <div style="font-size:0.8rem;font-weight:600;color:var(--vi-text-sec);font-variant-numeric:tabular-nums;">
                Sorted: {total_sort} &nbsp;|&nbsp; Pass: {pass_sort} &nbsp;|&nbsp; Fail: {fail_sort} &nbsp;|&nbsp; Yield: {yield_rate:.0f}%
            </div>
        </div>
        <div class="vi-fsm-strip">{step_html}</div>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every=0.5)
def _live_telemetry_fragment() -> None:
    """Lightweight 2 Hz telemetry & status updater (keeps MJPEG <img> completely flicker-free)."""
    hub = get_shared_hardware_hub()
    worker: Optional[LiveVisionWorker] = hub.get("live_worker") or st.session_state.get("live_vision_worker")
    hw_ctrl: Optional[HardwareController] = hub.get("hw_controller") or st.session_state.get("hw_controller")

    if hw_ctrl is not None:
        _render_live_telemetry(hw_ctrl)
    if worker is None:
        return

    status, err_msg, jpeg_bytes, summary = worker.get_latest_snapshot()

    if status == "CAMERA_ERROR":
        st.error(err_msg or "Failed to open webcam.")
        if st.button("Retry Camera", key="retry_live_cam_btn", use_container_width=True):
            with hub["lock"]:
                if hub.get("live_worker") is not None:
                    hub["live_worker"].stop()
                hub["live_worker"] = None
                hub["stream_owner_id"] = None
            st.session_state.pop("live_vision_worker", None)
            st.rerun()
    elif jpeg_bytes is None:
        stage_msg = summary.get("stage", "Starting camera...")
        st.info(stage_msg)
    elif worker.mjpeg_port is None:
        st.image(jpeg_bytes, use_container_width=True)

    c_info1, c_info2 = st.columns(2)
    c_info1.caption(f"HUD: **{summary.get('verdict', 'READY')}** | {summary.get('detail', '')} | **{summary.get('fps', 0.0):.0f} FPS**")
    if summary.get("last_sort_event"):
        c_info2.caption(f"Last Sorted: `{summary['last_sort_event']}`")

    if hw_ctrl is not None:
        logs = hw_ctrl.get_serial_log()
        if logs:
            with st.expander("ESP32 / Hardware Activity Log", expanded=False):
                st.code("\n".join(logs[-10:]), language="text")


def render_live_inspection(app, product_id: str) -> None:
    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    if not trained_models:
        st.warning("No trained model available for this product. Train a model first in AI Model Training.")
        return

    # Top Configuration Strip: Model + Hardware Port Connection
    available_ports = list_available_ports()
    detected_port = find_esp32_port()

    with st.container(border=True):
        m_col1, m_col2 = st.columns([2.2, 1.0], gap="medium", vertical_alignment="bottom")
        with m_col1:
            model_options = {
                f"{m.model_id} ({getattr(m, 'model_type', 'classifier').upper()}, v{m.version})": m
                for m in trained_models
            }
            sel_name = st.selectbox(
                "Live Inspection Model",
                options=list(model_options.keys()),
                index=len(model_options) - 1,
                key=f"live_model_sel_{product_id}",
            )
            selected_model: ModelInfo = model_options[sel_name]
            model_id = selected_model.model_id
        with m_col2:
            m_type = getattr(selected_model, "model_type", "classifier").upper()
            st.markdown(
                f"""
                <div style="display:flex;flex-wrap:wrap;gap:0.45rem;padding-bottom:0.25rem;">
                    {badge_html(f"Type: {m_type}", "indigo")}
                    {badge_html(f"Threshold: {selected_model.threshold:.2f}", "neutral")}
                </div>
                """,
                unsafe_allow_html=True,
            )

        hw_col1, hw_col2, hw_col3 = st.columns([1.5, 1.0, 0.7], gap="medium", vertical_alignment="bottom")
        with hw_col1:
            conn_choice = st.radio(
                "Hardware Controller",
                ["Simulation Mode (Virtual Conveyor)", f"Physical ESP32 ({detected_port or 'Not Detected'})"],
                index=1 if detected_port else 0,
                horizontal=True,
                key="hw_mode_radio_global",
            )
            use_sim = "Simulation" in conn_choice
        with hw_col2:
            chosen_port = None
            if not use_sim:
                port_choices = available_ports or ([detected_port] if detected_port else ["None"])
                default_idx = port_choices.index(detected_port) if detected_port in port_choices else 0
                chosen_port = st.selectbox("ESP32 COM Port", port_choices, index=default_idx, key="esp32_port_sel")
                if chosen_port == "None":
                    chosen_port = None
        with hw_col3:
            reconnect_clicked = st.button("Reconnect", use_container_width=True, help="Reconnect to ESP32 serial port")

    if "ui_session_id" not in st.session_state:
        st.session_state["ui_session_id"] = uuid.uuid4().hex[:8]
    ui_session_id: str = st.session_state["ui_session_id"]

    # Process-wide shared ESP32/trigger hub prevents PermissionError(COM3) across tabs & refreshes.
    # Never access st.session_state inside callbacks invoked from background threads.
    hub = get_shared_hardware_hub()
    trig_evt = hub["trigger_event"]
    st.session_state["hw_trigger_event"] = trig_evt

    desired_target = "SIM" if use_sim else f"HW:{chosen_port}"
    with hub["lock"]:
        cur_hw: Optional[HardwareController] = hub["hw_controller"]
        need_hw_connect = (
            cur_hw is None
            or hub["hw_target_mode"] != desired_target
            or reconnect_clicked
        )
        if need_hw_connect:
            if cur_hw is not None:
                try:
                    cur_hw.disconnect()
                except Exception:
                    pass
                time.sleep(0.25)
            hw = HardwareController(port=chosen_port if not use_sim else None, simulate=use_sim)
            hw.connect()
            hub["hw_controller"] = hw
            hub["hw_target_mode"] = desired_target
            if hub.get("live_worker") is not None:
                hub["live_worker"].set_hw_controller(hw)

        hw_ctrl: HardwareController = hub["hw_controller"]
        hw_ctrl.on_trigger_callback = trig_evt.set
        st.session_state["hw_controller"] = hw_ctrl

    if not use_sim and hw_ctrl.last_error:
        st.warning(
            f"Could not open `{chosen_port or 'ESP32'}`: `{hw_ctrl.last_error}`. "
            "Close **Arduino IDE Serial Monitor / Plotter** and any older `streamlit run` terminal holding this port, then click **Reconnect**. "
            "(Running in Simulation fallback meanwhile.)"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Desktop Two-Column Live Workspace: Stream + Telemetry (Left) | Controls + Hardware Bench (Right)
    col_feed, col_ctrl = st.columns([1.65, 1.0], gap="medium")

    with col_ctrl:
        with st.container(border=True):
            render_section_heading("Stream Settings", "Configure USB webcam and trigger mode")
            run_stream = st.toggle("ACTIVATE LIVE STREAM", value=False, key="live_stream_toggle")
            cam_choices = {"Auto (Scan 0, 1, 2)": -1, "Camera 0": 0, "Camera 1": 1, "Camera 2": 2}
            cam_label = st.selectbox("Camera Device", list(cam_choices.keys()), index=0, key="live_cam_idx")
            cam_idx = cam_choices[cam_label]
            fps_target = st.slider("Target Frame Rate (FPS)", 15, 30, 30, step=5, key="live_fps_target")
            sort_mode = st.radio(
                "Sorting Trigger Mode",
                ["ESP32 Triggered", "Continuous Cooldown"],
                index=0,
                key="live_sort_mode",
                help="ESP32 Triggered sorts & logs only on IR trigger (or Trigger Inspect); Continuous Cooldown sorts every ~3.5s.",
            )
            auto_log_db = st.checkbox("Auto-log verdicts to Audit Database", value=True, key="live_auto_log")

            st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
            render_section_heading("Conveyor & Actuator Controls", "Direct ESP32 or virtual bench triggers")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Simulate Feed", use_container_width=True, help="Simulate entrance IR detecting item"):
                    hw_ctrl.simulate_conveyor_arrival()
                    st.toast("Entrance IR triggered: Dual motors feeding forward.")
            with b2:
                if st.button("Trigger Inspect", type="primary", use_container_width=True, help="Capture current frame, run AI, sort, and log"):
                    if not hw_ctrl.simulate and hw_ctrl.metrics.get("conveyor_state") == "INSPECTING":
                        trig_evt.set()
                    else:
                        hw_ctrl.trigger_manual_inspection()
                    st.toast("Inspection trigger fired.")

            b3, b4 = st.columns(2)
            with b3:
                if st.button("Test Servo", use_container_width=True):
                    hw_ctrl.test_servo()
                    st.toast("Servo sweep: Accept (170 deg) -> Reject (120 deg) -> Standby (170 deg)")
            with b4:
                if st.button("Jog Motors", use_container_width=True, help="Manually start / stop both conveyor motors"):
                    cur_run = not st.session_state.get("dual_motor_running", False)
                    st.session_state["dual_motor_running"] = cur_run
                    hw_ctrl.jog_motor(cur_run)
                    st.toast(f"Dual Motors {'STARTED' if cur_run else 'STOPPED'}")

            b5, b6 = st.columns(2)
            with b5:
                if st.button("Test LEDs", use_container_width=True):
                    hw_ctrl.test_indicators()
                    st.toast("Testing LEDs and buzzer pattern")
            with b6:
                if st.button("Reset Counts", use_container_width=True):
                    hw_ctrl.reset_metrics()
                    st.rerun()

        with st.expander("Hardware Pipeline Pinout", expanded=False):
            st.markdown(
                "- **Entrance IR (GPIO 4)**: Wakes system & starts dual motors\n"
                "- **Camera Zone IR (GPIO 14)**: Pauses belt under camera\n"
                "- **Overhead USB Camera**: Real-time AI visual inspection\n"
                "- **Dual Motors (19/18/5 & 23/33/22)**: Synchronized L298N Motor A & B\n"
                "- **Servo Gate (GPIO 13)**: 170 deg Pass / 120 deg Reject + 3.0s clear dwell"
            )

    with col_feed:
        with st.container(border=True):
            render_section_heading("Machine-Vision Camera Feed", "Disable browser camera capture in Dataset/Test tabs before streaming")
            with hub["lock"]:
                worker: Optional[LiveVisionWorker] = hub["live_worker"]
                st.session_state["live_vision_worker"] = worker

                if run_stream:
                    hub["stream_owner_id"] = ui_session_id
                    need_restart = (
                        worker is None
                        or worker.cam_idx != cam_idx
                        or (not worker.is_running() and worker.status != "CAMERA_ERROR")
                    )
                    if need_restart:
                        if worker is not None:
                            worker.stop()
                        worker = LiveVisionWorker(
                            app=app,
                            hw_ctrl=hw_ctrl,
                            trigger_event=trig_evt,
                            product_id=product_id,
                            model_id=model_id,
                            cam_idx=cam_idx,
                            fps_target=fps_target,
                            auto_log_db=auto_log_db,
                            sort_mode=sort_mode,
                            inference_lock=get_inference_lock(),
                        )
                        worker.start()
                        hub["live_worker"] = worker
                        st.session_state["live_vision_worker"] = worker
                    else:
                        worker.update_config(
                            hw_ctrl=hw_ctrl,
                            product_id=product_id,
                            model_id=model_id,
                            fps_target=fps_target,
                            auto_log_db=auto_log_db,
                            sort_mode=sort_mode,
                        )
                else:
                    if worker is not None and hub.get("stream_owner_id") in (None, ui_session_id):
                        worker.stop()
                        hub["live_worker"] = None
                        hub["stream_owner_id"] = None
                        worker = None
                        st.session_state.pop("live_vision_worker", None)

            if run_stream and worker is not None:
                if worker.mjpeg_port and worker.status != "CAMERA_ERROR":
                    stream_url = f"http://127.0.0.1:{worker.mjpeg_port}/stream.mjpg?id={worker.stream_id}"
                    st.markdown(
                        f'<img src="{stream_url}" class="vi-stream-frame" alt="Live Inspection Feed" />',
                        unsafe_allow_html=True,
                    )
                _live_telemetry_fragment()
            elif worker is not None and worker.is_running():
                st.warning("Live camera stream is already active in another tab/session.")
                if st.button("Take Over / Stop Active Stream", use_container_width=True):
                    with hub["lock"]:
                        if hub["live_worker"] is not None:
                            hub["live_worker"].stop()
                        hub["live_worker"] = None
                        hub["stream_owner_id"] = None
                    st.rerun()
                _render_live_telemetry(hw_ctrl)
            else:
                st.info("Enable ACTIVATE LIVE STREAM on the right panel to start non-blocking camera inspection.")
                _render_live_telemetry(hw_ctrl)
                logs = hw_ctrl.get_serial_log()
                if logs:
                    with st.expander("ESP32 / Hardware Activity Log", expanded=False):
                        st.code("\n".join(logs[-10:]), language="text")
