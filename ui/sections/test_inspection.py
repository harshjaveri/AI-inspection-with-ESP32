"""Section 3: Single-Image Test Inspection & Auditor Verification."""

from __future__ import annotations

import html
import time
from typing import Optional
import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from core.detection_overlay import draw_detections

from models.data_models import ModelInfo
from models.enums import InspectionResult, ModelStatus
from ui.components import badge_html, create_heatmap_overlay, render_section_heading


def render_test_inspection(app, product_id: str, get_inference_lock) -> None:
    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    if not trained_models:
        st.warning("No trained model available for this product. Train a model first in AI Model Training.")
        return

    with st.container(border=True):
        col_sel1, col_sel2 = st.columns([2.2, 1.0], gap="medium", vertical_alignment="bottom")
        with col_sel1:
            model_options = {
                f"{m.model_id} ({getattr(m, 'model_type', 'classifier').upper()}, v{m.version})": m
                for m in trained_models
            }
            sel_name = st.selectbox(
                "Selected Inspection Model",
                options=list(model_options.keys()),
                index=0,
                key=f"insp_model_sel_{product_id}",
            )
            selected_model: ModelInfo = model_options[sel_name]
        with col_sel2:
            m_type = getattr(selected_model, "model_type", "classifier")
            st.markdown(
                f"""
                <div style="display:flex;flex-wrap:wrap;gap:0.45rem;padding-bottom:0.25rem;">
                    {badge_html(f"Type: {m_type.upper()}", "indigo")}
                    {badge_html(f"Threshold: {selected_model.threshold:.2f}", "neutral")}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    col_in1, col_in2 = st.columns([1, 1], gap="medium")
    img_to_inspect: Optional[Image.Image] = None
    input_source_desc = ""

    with col_in1:
        with st.container(border=True):
            render_section_heading("Input Sample", "Upload an image or snap a photo from the browser camera")
            mode = st.radio(
                "Inspection Input Source",
                ["Upload Image File", "Capture with Webcam"],
                horizontal=True,
                key=f"insp_input_mode_{product_id}",
            )

            if mode == "Capture with Webcam":
                cam_file = st.camera_input("Capture part from webcam", key=f"inspect_webcam_{product_id}")
                if cam_file:
                    try:
                        img_to_inspect = Image.open(cam_file)
                        input_source_desc = "Webcam Live Capture"
                    except Exception as e:
                        st.error(f"Camera capture error: {e}")
            else:
                file = st.file_uploader(
                    "Choose product image to inspect",
                    type=["png", "jpg", "jpeg", "webp"],
                    key=f"inspect_file_uploader_{product_id}",
                )
                if file:
                    try:
                        img_to_inspect = Image.open(file)
                        input_source_desc = f"Uploaded File ({file.name})"
                    except Exception as e:
                        st.error(f"Image load error: {e}")

    with col_in2:
        with st.container(border=True):
            render_section_heading("Input Preview & Execution", "Run inference on the staged sample")
            if img_to_inspect:
                st.image(img_to_inspect, caption=input_source_desc, use_container_width=True)
                btn_col1, btn_col2 = st.columns(2)
                run_clicked = btn_col1.button("Inspect Captured Image", type="primary", use_container_width=True)
                clear_clicked = btn_col2.button("Clear / Retake", use_container_width=True)

                if clear_clicked:
                    st.session_state.pop("last_inspection", None)
                    st.rerun()

                if run_clicked:
                    with st.spinner("Executing local AI visual inspection..."):
                        t0 = time.time()
                        try:
                            with get_inference_lock():
                                rec = app.inspection_engine.inspect_image(
                                    product_id=product_id,
                                    image=img_to_inspect,
                                    model_id=selected_model.model_id,
                                )
                                latency_ms = (time.time() - t0) * 1000

                                heatmap = None
                                if m_type == "anomaly":
                                    heatmap = app.inspection_engine.generate_heatmap(
                                        product_id=product_id,
                                        image=img_to_inspect,
                                        model_id=selected_model.model_id,
                                    )

                            st.session_state["last_inspection"] = {
                                "record": rec,
                                "latency_ms": latency_ms,
                                "threshold": selected_model.threshold,
                                "model_id": selected_model.model_id,
                                "model_type": m_type,
                                "heatmap": heatmap,
                            }
                        except Exception as e:
                            st.error(f"Inspection failed: {e}")
            else:
                st.info("Select or capture a sample image on the left to inspect.")

    # Verdict Display
    if "last_inspection" in st.session_state and st.session_state["last_inspection"]["record"].product_id == product_id:
        last = st.session_state["last_inspection"]
        rec = last["record"]
        latency_ms = last["latency_ms"]
        threshold = last["threshold"]
        m_type = last["model_type"]
        heatmap = last.get("heatmap")

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        res_c1, res_c2, res_c3 = st.columns([1.1, 1.0, 1.0], gap="medium")

        with res_c1:
            with st.container(border=True):
                render_section_heading("Visual Inspection Verdict", f"Model: {rec.model_id} ({m_type.upper()})")
                if rec.decision == InspectionResult.PASS:
                    label_text = "CAPPED (GOOD)" if product_id == "ballpoint-pen" else "PASS (Flawless)"
                    v_cls = "vi-verdict-pass"
                    v_title = f"PASS — {label_text}"
                elif rec.decision in (InspectionResult.REJECT, InspectionResult.DEFECT):
                    label_text = "UNCAPPED (BAD)" if product_id == "ballpoint-pen" else "REJECT (Defective)"
                    v_cls = "vi-verdict-reject"
                    v_title = f"REJECT — {label_text}"
                else:
                    v_cls = "vi-verdict-review"
                    v_title = "REVIEW — Uncertain Sample"

                st.markdown(
                    f"""
                    <div class="vi-verdict-box {v_cls}">
                        <div class="vi-verdict-title">{html.escape(v_title)}</div>
                        <div class="vi-verdict-meta">Latency: {latency_ms:.1f} ms · Cutoff: {threshold:.2f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if rec.prediction:
                    defect_score = rec.prediction.defect_score
                    st.progress(min(1.0, max(0.0, defect_score)))
                    score_lbl = "Anomaly Score" if m_type == "anomaly" else "Defect Probability"
                    st.caption(f"{score_lbl}: **{defect_score:.2%}** (Threshold: {threshold:.2f})")
                    m1, m2 = st.columns(2)
                    m1.metric("Confidence", f"{rec.prediction.confidence:.2%}")
                    m2.metric("Latency", f"{latency_ms:.1f} ms")

                aud_c1, aud_c2 = st.columns(2)
                if aud_c1.button("Confirm & Log", type="primary", use_container_width=True):
                    app.inspection_logger.log_inspection(rec)
                    st.success("Result logged to audit trail.")
                if aud_c2.button("Override Decision", use_container_width=True):
                    new_decision = InspectionResult.REJECT if rec.decision == InspectionResult.PASS else InspectionResult.PASS
                    rec.decision = new_decision
                    rec.review_notes = f"Manually overridden to {new_decision.value} by quality auditor."
                    app.inspection_logger.log_inspection(rec)
                    st.warning(f"Overridden to {new_decision.value} and logged to database.")

        with res_c2:
            with st.container(border=True):
                render_section_heading("Inspected Image")
                if img_to_inspect:
                    st.image(img_to_inspect, use_container_width=True)

        with res_c3:
            with st.container(border=True):
                detections = rec.prediction.detections if rec.prediction else None
                render_section_heading("Defect Heatmap" if detections is None else "YOLO Detections")
                if detections is not None and img_to_inspect:
                    upright = ImageOps.exif_transpose(img_to_inspect).convert("RGB")
                    boxed = draw_detections(cv2.cvtColor(np.array(upright), cv2.COLOR_RGB2BGR), detections)
                    shown = [d for d in detections if d.confidence >= 0.25]
                    st.image(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB), use_container_width=True)
                    st.caption(", ".join(f"{d.label} {d.confidence:.0%}" for d in shown) or "Nothing detected.")
                elif heatmap is not None and img_to_inspect:
                    overlay_img = create_heatmap_overlay(img_to_inspect, heatmap)
                    st.image(overlay_img, caption="Spatial Anomaly Localization", use_container_width=True)
                else:
                    st.info("Spatial heatmaps are generated for PatchCore/PaDiM anomaly models. Binary classifiers output whole-image scores.")
