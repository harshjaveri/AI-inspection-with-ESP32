"""
Streamlit Web Application — Configurable AI Visual Inspection Platform.

Provides a rich, interactive web dashboard for:
1. Product profile creation and management.
2. Dataset collection (file uploads & interactive webcam capture with duplicate prevention).
3. Local model training (Supervised Binary Classifier & Small-Data Anomaly Detection).
4. Real-time visual inspection (webcam capture, uploads, threshold tuning, and anomaly heatmaps).
5. Audit trail history and analytics export.
"""

from __future__ import annotations

import hashlib
import io
import time
import threading
import uuid
from typing import Optional
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.cm as cm

from app_factory import create_app
from models.enums import InspectionResult, ModelStatus
from models.data_models import ModelInfo
from core.hardware_controller import HardwareController, find_esp32_port, list_available_ports
from core.live_vision_worker import LiveVisionWorker

# Page Configuration
st.set_page_config(
    page_title="AI Visual Inspection Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0b1120 0%, #111827 50%, #0f172a 100%);
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        margin-bottom: 12px;
    }
    .status-badge {
        display: inline-block;
        padding: 8px 18px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.25rem;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
    }
    .status-pass {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
    }
    .status-reject {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid #ef4444;
        color: #f87171;
    }
    .status-review {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid #f59e0b;
        color: #fbbf24;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.25s ease;
    }
    .stream-panel {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-radius: 12px;
        padding: 14px;
        backdrop-filter: blur(8px);
        margin-bottom: 14px;
    }
    .hud-tag {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 700;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_platform_app():
    """Initialize composition root once."""
    return create_app()


@st.cache_resource
def get_inference_lock() -> threading.Lock:
    """Shared lock protecting model loading/inference across threads."""
    return threading.Lock()


@st.cache_resource
def get_shared_hardware_hub() -> dict:
    """Process-wide ESP32/webcam owner so refreshes and extra tabs never collide on COM3 or Camera 0."""
    return {
        "lock": threading.RLock(),
        "hw_controller": None,
        "hw_target_mode": None,
        "trigger_event": threading.Event(),
        "live_worker": None,
        "stream_owner_id": None,
    }


def get_cached_validation(app, product_id: str, ds_summary, force: bool = False):
    """Cache dataset validation unless image counts change or forced."""
    cache = st.session_state.setdefault("validation_cache", {})
    cache_key = (product_id, ds_summary.good_count, ds_summary.bad_count)
    if force or cache_key not in cache:
        cache[cache_key] = app.dataset_validator.validate_dataset(ds_summary)
    return cache[cache_key]


def create_heatmap_overlay(pil_image: Image.Image, heatmap_arr: np.ndarray) -> Image.Image:
    """Create a blended color heatmap overlay for visual defect localization."""
    h_min, h_max = float(heatmap_arr.min()), float(heatmap_arr.max())
    norm_heat = (heatmap_arr - h_min) / max(h_max - h_min, 1e-6)
    colored = cm.jet(norm_heat)[:, :, :3]
    colored = (colored * 255).astype(np.uint8)
    heat_pil = Image.fromarray(colored).resize(pil_image.size, Image.Resampling.BILINEAR)
    return Image.blend(pil_image.convert("RGB"), heat_pil, alpha=0.45)


def render_sidebar(app):
    st.sidebar.title("Visual Inspection AI")
    st.sidebar.caption("Local Small-Data Vision Platform")
    st.sidebar.markdown("---")

    products = app.product_mgr.list_products()
    product_options = {p.name: p.id for p in products}

    st.sidebar.subheader("Select Product")
    if not products:
        st.sidebar.info("No products created yet. Create your first product below.")
        selected_product_id = None
    else:
        selected_product_name = st.sidebar.selectbox(
            "Active Product Profile",
            options=list(product_options.keys()),
            key="product_selector"
        )
        selected_product_id = product_options[selected_product_name]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Create New Product")
    with st.sidebar.form("new_product_form", clear_on_submit=True):
        new_name = st.text_input("Product Name", placeholder="e.g. Metal Washer, PCB Board")
        new_desc = st.text_area("Description", placeholder="Optional inspection specs...", height=68)
        submitted = st.form_submit_button("Create Product", use_container_width=True)
        if submitted and new_name.strip():
            try:
                p = app.product_mgr.create_product(name=new_name.strip(), description=new_desc.strip())
                st.sidebar.success(f"Product '{p.name}' created!")
                st.rerun()
            except ValueError as e:
                st.sidebar.error(str(e))

    return selected_product_id


def render_product_header(app, product_id: str | None):
    if not product_id:
        st.warning("Select or create a product profile in the sidebar to get started.")
        return None

    product = app.product_mgr.get_product(product_id)
    if not product:
        st.error("Product profile not found.")
        return None

    ds_summary = app.dataset_mgr.get_dataset_summary(product_id)
    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"### {product.name}")
        st.caption(product.description or "No description provided.")
    with col2:
        st.metric(
            "Dataset Images",
            ds_summary.total_images,
            delta=f"Good: {ds_summary.good_count} | Bad: {ds_summary.bad_count}"
        )
    with col3:
        validation = get_cached_validation(app, product_id, ds_summary)
        st.metric("Dataset Readiness", validation.status.value.upper())
    with col4:
        model_count = len(trained_models)
        status_str = f"{model_count} MODEL(S)" if model_count > 0 else "UNTRAINED"
        st.metric("Trained Models", status_str)

    st.markdown("---")
    return product


def tab_dataset_management(app, product_id: str):
    st.header("1. Dataset Collection & Management")
    st.markdown("Upload or snap images of **GOOD** (flawless) and **BAD** (defective) parts to train product models.")

    # Section A: Webcam Dataset Capture (on-demand so browser doesn't lock webcam from Live Inspect)
    with st.expander("Capture Training Images with Webcam", expanded=False):
        st.subheader("Webcam Training Sample Capture")
        enable_ds_cam = st.checkbox(
            "Enable Browser Webcam Capture (uncheck before using Tab 4 Live Inspect)",
            value=False,
            key=f"enable_ds_cam_{product_id}",
        )
        c1, c2 = st.columns([1, 1])

        with c1:
            cam_label = st.radio(
                "Select image classification label:",
                ["GOOD (Flawless item)", "BAD (Defective item)"],
                horizontal=True,
                key=f"ds_cam_lbl_{product_id}"
            )
            target_label = "good" if "GOOD" in cam_label else "bad"

            cam_file = (
                st.camera_input("Snap image using webcam", key=f"ds_camera_input_{product_id}")
                if enable_ds_cam
                else None
            )

        with c2:
            if cam_file:
                cam_bytes = cam_file.getvalue()
                cam_hash = hashlib.md5(cam_bytes).hexdigest()
                img_preview = Image.open(cam_file)
                st.image(img_preview, caption=f"Captured Preview — Label: {target_label.upper()}", use_container_width=True)

                saved_hashes = st.session_state.setdefault("saved_camera_hashes", set())
                is_already_saved = cam_hash in saved_hashes

                b1, b2 = st.columns(2)
                if is_already_saved:
                    st.info("This image has already been saved to the dataset.")
                else:
                    if b1.button(f"Save Image as {target_label.upper()}", type="primary", use_container_width=True):
                        filename = f"{target_label}_cam_{int(time.time())}_{cam_hash[:6]}.png"
                        app.dataset_mgr.add_image(product_id, target_label, img_preview, filename)
                        saved_hashes.add(cam_hash)
                        st.success(f"Saved {target_label.upper()} image to dataset!")
                        st.rerun()

                if b2.button("Retake / Discard", use_container_width=True):
                    if cam_hash in saved_hashes:
                        saved_hashes.remove(cam_hash)
                    st.info("Ready for next capture.")
                    st.rerun()

    st.markdown("---")

    # Section B: Multi-Image File Uploads (Phase 4 preservation)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Upload GOOD Examples")
        good_files = st.file_uploader(
            "Upload Flawless Images",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key=f"good_uploader_{product_id}"
        )
        if good_files:
            if st.button(f"Save {len(good_files)} GOOD Images", key=f"save_good_{product_id}"):
                count = 0
                for f in good_files:
                    img = Image.open(f)
                    app.dataset_mgr.add_image(product_id, "good", img, f.name)
                    count += 1
                st.success(f"Added {count} GOOD images!")
                st.rerun()

    with col2:
        st.subheader("Upload BAD Examples")
        bad_files = st.file_uploader(
            "Upload Defective Images",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key=f"bad_uploader_{product_id}"
        )
        if bad_files:
            if st.button(f"Save {len(bad_files)} BAD Images", key=f"save_bad_{product_id}"):
                count = 0
                for f in bad_files:
                    img = Image.open(f)
                    app.dataset_mgr.add_image(product_id, "bad", img, f.name)
                    count += 1
                st.success(f"Added {count} BAD images!")
                st.rerun()

    st.markdown("---")

    # Section C: Synthetic Dataset Quick Test Generator
    with st.expander("Quick Test: Generate Synthetic Sample Dataset"):
        st.write("Generate synthetic washer/disk images for instant pipeline verification.")
        c1, c2, c3 = st.columns([2, 2, 3])
        synth_good = c1.number_input("GOOD count", min_value=5, max_value=100, value=20, key=f"synth_g_{product_id}")
        synth_bad = c2.number_input("BAD count", min_value=5, max_value=100, value=20, key=f"synth_b_{product_id}")
        if c3.button("Generate Synthetic Dataset", key=f"gen_synth_{product_id}"):
            with st.spinner("Generating synthetic product images..."):
                from scripts.generate_synthetic_dataset import generate_dataset_for_product
                generate_dataset_for_product(app, product_id, synth_good, synth_bad)
                st.success("Synthetic dataset generated successfully!")
                st.rerun()

    # Section D: Image Gallery View
    st.subheader("Dataset Image Gallery")
    category = st.radio("Filter Category", ["ALL", "GOOD", "BAD"], horizontal=True, key=f"filter_cat_{product_id}")

    if category == "ALL":
        images = [("GOOD", p) for p in app.dataset_mgr.list_images(product_id, "good")] + \
                 [("BAD", p) for p in app.dataset_mgr.list_images(product_id, "bad")]
    else:
        images = [(category, p) for p in app.dataset_mgr.list_images(product_id, category.lower())]

    if not images:
        st.info("No images uploaded for this category yet.")
    else:
        cols = st.columns(6)
        for idx, (lbl, img_path) in enumerate(images[:24]):
            with cols[idx % 6]:
                try:
                    img = Image.open(img_path)
                    st.image(img, caption=f"{lbl}: {img_path.name[:12]}", use_container_width=True)
                    if st.button("Remove", key=f"del_{img_path.name}_{idx}"):
                        app.dataset_mgr.remove_images(product_id, lbl.lower(), [img_path.name])
                        st.rerun()
                except Exception:
                    st.error(f"Error loading {img_path.name}")

        if len(images) > 24:
            st.caption(f"Showing first 24 of {len(images)} images.")


def tab_model_training(app, product_id: str):
    st.header("2. AI Model Training & Fine-Tuning")
    ds_summary = app.dataset_mgr.get_dataset_summary(product_id)
    val_col1, val_col2 = st.columns([4, 1])
    with val_col2:
        force_reval = st.button("Re-validate", key=f"reval_{product_id}", use_container_width=True)
    validation = get_cached_validation(app, product_id, ds_summary, force=force_reval)
    with val_col1:
        st.subheader("Dataset Readiness Audit")
    for check in validation.checks:
        tag = "[PASS]" if check["passed"] else ("[WARN]" if check["severity"] == "warning" else "[FAIL]")
        st.markdown(f"- **{tag} {check['name']}**: {check['message']}")

    st.markdown("---")
    st.subheader("Select Training Algorithm")

    model_type_choice = st.radio(
        "Choose Model Architecture:",
        [
            "Supervised Binary Classifier (Requires both GOOD and BAD images)",
            "Small-Data Anomaly Detector (PatchCore/PaDiM — Learns from GOOD images only)"
        ],
        key=f"m_arch_choice_{product_id}"
    )

    is_anomaly_mode = "Anomaly" in model_type_choice

    if not is_anomaly_mode and not validation.is_trainable:
        st.error(f"Cannot start Supervised Classifier training: {validation.rejection_reason}")
        st.info("Tip: If you only have GOOD images, switch to 'Small-Data Anomaly Detector' above.")
        return

    if is_anomaly_mode and ds_summary.good_count < 3:
        st.error(f"Anomaly detector requires at least 3 GOOD images. Found {ds_summary.good_count}.")
        return

    # Hyperparameter columns
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        backbone = st.selectbox(
            "Backbone Network",
            ["resnet18", "efficientnet_b0", "mobilenetv3_small_100"],
            key=f"bb_select_{product_id}"
        )
    with col2:
        if is_anomaly_mode:
            anomaly_thresh = st.slider("Anomaly Reject Threshold", 0.10, 0.90, 0.50, 0.05, key=f"anom_th_{product_id}")
            epochs = 1
        else:
            epochs = st.slider("Training Epochs", min_value=5, max_value=50, value=15, step=5, key=f"ep_{product_id}")
    with col3:
        batch_size = st.select_slider("Batch Size", options=[4, 8, 16, 32], value=8, key=f"bs_{product_id}")
    with col4:
        if not is_anomaly_mode:
            lr = st.select_slider("Learning Rate", options=[0.01, 0.003, 0.001, 0.0003], value=0.001, key=f"lr_{product_id}")
    with col5:
        if not is_anomaly_mode:
            train_ratio = st.slider(
                "Train / Test Split",
                min_value=50,
                max_value=90,
                value=80,
                step=5,
                format="%d%%",
                help="Ratio of images for training vs testing (e.g. 80% Train, 20% Test)",
                key=f"split_ratio_{product_id}"
            )

    btn_label = "Train Anomaly Detector (GOOD-only)" if is_anomaly_mode else "Start Training Binary Classifier"
    if st.button(btn_label, use_container_width=True, type="primary", key=f"train_btn_{product_id}"):
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def on_progress(stage: str, progress: float, message: str):
            progress_bar.progress(min(1.0, max(0.0, float(progress))))
            status_text.markdown(f"**[{stage.upper()}]** {message}")

        with st.spinner("Training local inspection model..."):
            t_start = time.time()
            try:
                if is_anomaly_mode:
                    model_info = app.training_engine.train_anomaly(
                        product_id=product_id,
                        backbone=backbone,
                        threshold=anomaly_thresh,
                        progress_callback=on_progress,
                    )
                else:
                    tr_frac = train_ratio / 100.0
                    te_frac = round(1.0 - tr_frac, 2)
                    model_info = app.training_engine.train(
                        product_id=product_id,
                        backbone=backbone,
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=lr,
                        train_split=tr_frac,
                        val_split=0.0,
                        test_split=te_frac,
                        progress_callback=on_progress
                    )
                duration = time.time() - t_start
                st.success(f"Training complete in {duration:.1f}s. Saved model `{model_info.model_id}`.")

                m = model_info.metrics
                if m:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Accuracy", f"{m.accuracy:.2%}")
                    c2.metric("Defect Precision (BAD)", f"{m.precision:.2%}")
                    c3.metric("Defect Recall (BAD)", f"{m.recall:.2%}")
                    c4.metric("Defect F1 Score", f"{m.f1_score:.4f}")
            except Exception as e:
                st.error(f"Training failed: {e}")

    # Section: Manage Trained Models & Threshold Tuning
    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]
    if trained_models:
        st.markdown("---")
        st.subheader("Model Registry & Decision Threshold Tuning")

        model_dict = {f"{m.model_id} [{getattr(m, 'model_type', 'classifier').upper()}]": m for m in trained_models}
        sel_m_name = st.selectbox("Select Model to Inspect/Tune:", list(model_dict.keys()), key=f"tune_m_sel_{product_id}")
        selected_m = model_dict[sel_m_name]

        m_metrics = selected_m.metrics.to_dict() if selected_m.metrics else {}
        st.json({
            "Version": selected_m.model_id,
            "Type": getattr(selected_m, "model_type", "classifier"),
            "Created At": str(selected_m.created_at),
            "Decision Threshold": selected_m.threshold,
            "Metrics": m_metrics,
        })

        new_thresh = st.slider(
            "Calibrate Decision Threshold",
            0.05, 0.95, float(selected_m.threshold), 0.05,
            key=f"slider_th_{selected_m.model_id}"
        )
        if st.button("Save New Threshold", key=f"save_th_{selected_m.model_id}"):
            app.product_mgr.update_model_threshold(product_id, selected_m.model_id, new_thresh)
            st.success("Decision threshold updated!")
            st.rerun()


def tab_test_inspection(app, product_id: str):
    st.header("3. Test Inspection")
    st.caption("Single-frame testing, webcam snapshot verification, and decision threshold calibration.")

    # Fetch all ready models for this product
    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    if not trained_models:
        st.warning("No trained model available for this product. Please train a model first in Tab 2.")
        return

    # Allow selecting product model version
    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        model_options = {
            f"{m.model_id} ({getattr(m, 'model_type', 'classifier').upper()}, v{m.version})": m
            for m in trained_models
        }
        sel_name = st.selectbox(
            "Selected Inspection Model:",
            options=list(model_options.keys()),
            index=len(model_options) - 1,
            key=f"insp_model_sel_{product_id}"
        )
        selected_model: ModelInfo = model_options[sel_name]
    with col_sel2:
        m_type = getattr(selected_model, "model_type", "classifier")
        st.metric("Model Architecture", m_type.upper(), delta=f"Threshold: {selected_model.threshold:.2f}")

    st.markdown("---")

    # Separate Upload and Webcam Options (default to Upload so browser doesn't lock webcam from Live Inspect)
    mode = st.radio(
        "Inspection Input Source:",
        ["Upload Image File", "Capture with Webcam"],
        horizontal=True,
        key=f"insp_input_mode_{product_id}"
    )

    img_to_inspect: Optional[Image.Image] = None
    input_source_desc = ""

    col_in1, col_in2 = st.columns([1, 1])

    with col_in1:
        if mode == "Capture with Webcam":
            st.subheader("Webcam Image Capture")
            cam_file = st.camera_input("Capture part from webcam", key=f"inspect_webcam_{product_id}")
            if cam_file:
                try:
                    img_to_inspect = Image.open(cam_file)
                    input_source_desc = "Webcam Live Capture"
                except Exception as e:
                    st.error(f"Camera capture error: {e}")
        else:
            st.subheader("Upload Test Image")
            file = st.file_uploader(
                "Choose product image to inspect",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"inspect_file_uploader_{product_id}"
            )
            if file:
                try:
                    img_to_inspect = Image.open(file)
                    input_source_desc = f"Uploaded File ({file.name})"
                except Exception as e:
                    st.error(f"Image load error: {e}")

    with col_in2:
        if img_to_inspect:
            st.subheader("Preview Input Image")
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

                            # Also fetch heatmap if anomaly model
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

    # Display Inspection Results
    if "last_inspection" in st.session_state and st.session_state["last_inspection"]["record"].product_id == product_id:
        last = st.session_state["last_inspection"]
        rec = last["record"]
        latency_ms = last["latency_ms"]
        threshold = last["threshold"]
        m_type = last["model_type"]
        heatmap = last.get("heatmap")

        st.markdown("---")
        st.subheader("Visual Inspection Verdict")

        res_c1, res_c2, res_c3 = st.columns([1, 1, 1])

        with res_c1:
            st.caption(f"Inspected with Model: `{rec.model_id}` ({m_type.upper()})")
            if rec.decision == InspectionResult.PASS:
                label_text = "CAPPED (GOOD)" if product_id == "ballpoint-pen" else "PASS (Flawless)"
                st.markdown(f"<div class='status-badge status-pass'>PASS — {label_text}</div>", unsafe_allow_html=True)
            elif rec.decision in (InspectionResult.REJECT, InspectionResult.DEFECT):
                label_text = "UNCAPPED (BAD)" if product_id == "ballpoint-pen" else "REJECT (Defective)"
                st.markdown(f"<div class='status-badge status-reject'>REJECT — {label_text}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='status-badge status-review'>REVIEW (Uncertain)</div>", unsafe_allow_html=True)

            if rec.prediction:
                defect_score = rec.prediction.defect_score
                st.progress(min(1.0, max(0.0, defect_score)))
                if m_type == "anomaly":
                    st.caption(f"Anomaly Score: **{defect_score:.2%}** (Threshold: {threshold:.2f})")
                else:
                    st.caption(f"Defect Probability: **{defect_score:.2%}** (Threshold: {threshold:.2f})")
                st.metric("Confidence", f"{rec.prediction.confidence:.2%}")

            st.metric("Inference Latency", f"{latency_ms:.1f} ms")

        with res_c2:
            st.subheader("Input Image")
            if img_to_inspect:
                st.image(img_to_inspect, use_container_width=True)

        with res_c3:
            st.subheader("Defect Heatmap")
            if heatmap is not None and img_to_inspect:
                overlay_img = create_heatmap_overlay(img_to_inspect, heatmap)
                st.image(overlay_img, caption="Spatial Anomaly Localization Heatmap", use_container_width=True)
            else:
                st.info("Heatmaps are generated for PatchCore/PaDiM anomaly models. Supervised binary classifiers output whole-image probabilities.")

        st.markdown("---")
        st.subheader("Auditor Verification & Audit Logging")
        aud_c1, aud_c2 = st.columns(2)
        if aud_c1.button("Confirm Verdict & Log to Database", use_container_width=True):
            app.inspection_logger.log_inspection(rec)
            st.success("Result logged to audit trail.")
        if aud_c2.button("Override Decision", use_container_width=True):
            new_decision = InspectionResult.REJECT if rec.decision == InspectionResult.PASS else InspectionResult.PASS
            rec.decision = new_decision
            rec.review_notes = f"Manually overridden to {new_decision.value} by quality auditor."
            app.inspection_logger.log_inspection(rec)
            st.warning(f"Overridden to {new_decision.value} and logged to database!")


def _render_live_telemetry(hw_ctrl: HardwareController):
    """Render live conveyor state badge and yield metrics."""
    m = hw_ctrl.metrics
    conveyor_st = m.get("conveyor_state", "SLEEP")
    state_badge = {
        "SLEEP": "STANDBY (SLEEP)",
        "FEEDING": "CONVEYOR RUNNING",
        "INSPECTING": "INSPECTING (CAMERA)",
        "SORTING": "SERVO SORTING (CLEARING)"
    }.get(conveyor_st, conveyor_st)

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("**Dual-Motor Conveyor & Port:**")
        mode_lbl = "SIMULATION" if hw_ctrl.simulate else (hw_ctrl.active_port or "DISCONNECTED")
        st.info(f"**State:** {state_badge}\n\n**Port:** `{mode_lbl}`\n\n**Drive:** Dual Motors (Motor A & B)")
    with t_col2:
        st.markdown("**Sorting Yield Metrics:**")
        total_sort = m.get("total", 0)
        pass_sort = m.get("pass", 0)
        fail_sort = m.get("reject", 0)
        yield_rate = (pass_sort / total_sort * 100) if total_sort > 0 else 100.0
        st.metric("Conveyor Sorted Items", total_sort, delta=f"Pass: {pass_sort} | Fail: {fail_sort} ({yield_rate:.0f}% Yield)")


@st.fragment(run_every=0.5)
def _live_telemetry_fragment():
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


def tab_live_inspect(app, product_id: str):
    st.header("4. Live Inspect — Automated Conveyor & Machine Vision")
    st.caption("Non-blocking GPU machine-vision pipeline with synchronized ESP32 automated conveyor sorting and audit logging.")

    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    if not trained_models:
        st.warning("No trained model available for this product. Please train a model first in Tab 2.")
        return

    # Select inspection model
    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        model_options = {
            f"{m.model_id} ({getattr(m, 'model_type', 'classifier').upper()}, v{m.version})": m
            for m in trained_models
        }
        sel_name = st.selectbox(
            "Live Inspection Model:",
            options=list(model_options.keys()),
            index=len(model_options) - 1,
            key=f"live_model_sel_{product_id}"
        )
        selected_model: ModelInfo = model_options[sel_name]
        model_id = selected_model.model_id
    with col_m2:
        st.metric("Model Architecture", getattr(selected_model, "model_type", "classifier").upper(), delta=f"Threshold: {selected_model.threshold:.2f}")

    # Hardware connection & COM port selection
    st.markdown("---")
    available_ports = list_available_ports()
    detected_port = find_esp32_port()

    hw_col1, hw_col2, hw_col3 = st.columns([1.4, 1.0, 0.8])
    with hw_col1:
        conn_choice = st.radio(
            "Hardware Controller:",
            ["Simulation Mode (Virtual Conveyor)", f"Physical ESP32 ({detected_port or 'Not Detected'})"],
            index=1 if detected_port else 0,
            horizontal=True,
            key="hw_mode_radio_global"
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
        st.markdown("<br>", unsafe_allow_html=True)
        reconnect_clicked = st.button("Reconnect", use_container_width=True, help="Reconnect to ESP32 serial port")

    if "ui_session_id" not in st.session_state:
        st.session_state["ui_session_id"] = uuid.uuid4().hex[:8]
    ui_session_id: str = st.session_state["ui_session_id"]

    # Process-wide shared ESP32/trigger hub prevents PermissionError(COM3) across tabs & refreshes.
    # Never access st.session_state inside callbacks invoked from background threads!
    hub = get_shared_hardware_hub()
    trig_evt: threading.Event = hub["trigger_event"]
    st.session_state["hw_trigger_event"] = trig_evt

    desired_target = ("SIM" if use_sim else f"HW:{chosen_port}")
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

    # Diagnostics & Simulation Actions (Dual Motors + Sensors + Servo)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        if st.button("Simulate Feed", use_container_width=True, help="Simulate entrance IR sensor detecting item and starting dual conveyor motors"):
            hw_ctrl.simulate_conveyor_arrival()
            st.toast("Entrance IR triggered: Dual motors feeding forward...")
    with c2:
        if st.button("Trigger Inspect", use_container_width=True, help="Capture current frame, run AI, sort, and log"):
            if not hw_ctrl.simulate and hw_ctrl.metrics.get("conveyor_state") == "INSPECTING":
                trig_evt.set()
            else:
                hw_ctrl.trigger_manual_inspection()
            st.toast("Inspection trigger fired!")
    with c3:
        if st.button("Test Servo", use_container_width=True):
            hw_ctrl.test_servo()
            st.toast("Executed servo sweep: Accept (170°) -> Reject (120°) -> Standby (170°)")
    with c4:
        if st.button("Jog Motors", use_container_width=True, help="Manually start / stop both conveyor motors"):
            cur_run = not st.session_state.get("dual_motor_running", False)
            st.session_state["dual_motor_running"] = cur_run
            hw_ctrl.jog_motor(cur_run)
            st.toast(f"Dual Motors {'STARTED' if cur_run else 'STOPPED'}")
    with c5:
        if st.button("Test LEDs", use_container_width=True):
            hw_ctrl.test_indicators()
            st.toast("Testing LEDs and Buzzer alarm pattern")
    with c6:
        if st.button("Reset Counts", use_container_width=True):
            hw_ctrl.reset_metrics()
            st.rerun()

    st.markdown("---")
    st.subheader("Machine-Vision Camera Feed")

    cam_col1, cam_col2 = st.columns([1, 2.5])
    with cam_col1:
        cam_choices = {"Auto (Scan 0, 1, 2)": -1, "Camera 0": 0, "Camera 1": 1, "Camera 2": 2}
        cam_label = st.selectbox("Camera Device", list(cam_choices.keys()), index=0, key="live_cam_idx")
        cam_idx = cam_choices[cam_label]
        fps_target = st.slider("Target Frame Rate (FPS)", 15, 30, 30, step=5, key="live_fps_target")
        sort_mode = st.radio(
            "Sorting Trigger Mode:",
            ["ESP32 Triggered", "Continuous Cooldown"],
            index=0,
            key="live_sort_mode",
            help="ESP32 Triggered sorts & logs only on IR trigger (or Trigger Inspect button); Continuous Cooldown sorts automatically every ~3.5s."
        )
        auto_log_db = st.checkbox("Auto-log verdicts to Audit Database", value=True, key="live_auto_log")
        run_stream = st.toggle("ACTIVATE LIVE STREAM", value=False, key="live_stream_toggle")

        st.caption("Tip: Ensure browser webcam capture in Tab 1 / Tab 3 is disabled so OpenCV can open your USB webcam.")
        st.markdown("""
        **Active Hardware Pipeline (Top 3 System):**
        - **1. Entrance IR (Pin 4)**: Wakes system & starts dual motors
        - **2. Camera Zone IR (Pin 14)**: Pauses belt under camera
        - **3. Overhead PC Camera**: Real-time AI visual inspection
        - **Dual Motors (Pins 19,18,5 & 23,33,22)**: Synchronized Motor A & B
        - **Servo Gate (Pin 13)**: 170° (Pass/Standby) / 120° (Reject) -> Timed chute clear
        """)

    with cam_col2:
        with hub["lock"]:
            worker: Optional[LiveVisionWorker] = hub["live_worker"]
            st.session_state["live_vision_worker"] = worker

            if run_stream:
                hub["stream_owner_id"] = ui_session_id
                # Start or update background worker cleanly without restarting over CAMERA_ERROR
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
                    f'<img src="{stream_url}" style="width:100%; border-radius:10px; border:1px solid rgba(59,130,246,0.35); background:#0f172a;" alt="Live Inspection Feed" />',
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
            _render_live_telemetry(hw_ctrl)
            st.info("Enable **ACTIVATE LIVE STREAM** on the left to start live machine-vision inspection.")
            logs = hw_ctrl.get_serial_log()
            if logs:
                with st.expander("ESP32 / Hardware Activity Log", expanded=False):
                    st.code("\n".join(logs[-10:]), language="text")


def tab_inspection_logs(app, product_id: str):
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.header("5. Audit Logs & Inspection Analytics")
    with col_h2:
        if st.button("Refresh Audit Logs", use_container_width=True):
            st.rerun()

    records = app.inspection_logger.get_inspections(product_id=product_id, limit=200)

    if not records:
        st.info("No inspection records logged yet for this product.")
        return

    data = []
    for r in records:
        pred = r.get("prediction") or {}
        bad_prob = pred.get("probabilities", {}).get("BAD", 0.0) if isinstance(pred, dict) else 0.0
        conf = pred.get("confidence", 0.0) if isinstance(pred, dict) else 0.0
        data.append({
            "Record ID": str(r.get("inspection_id", ""))[:8],
            "Timestamp": str(r.get("timestamp", ""))[:19],
            "Model": str(r.get("model_id", "")),
            "Verdict": r.get("decision", ""),
            "Defect Score": f"{bad_prob:.2%}",
            "Confidence": f"{conf:.2%}",
            "Notes": r.get("review_notes", "") or "-"
        })

    df = pd.DataFrame(data)

    col1, col2, col3, col4 = st.columns(4)
    total_cnt = len(records)
    pass_cnt = sum(1 for r in records if r.get("decision") == InspectionResult.PASS.value)
    reject_cnt = sum(1 for r in records if r.get("decision") in (InspectionResult.REJECT.value, InspectionResult.DEFECT.value))
    review_cnt = sum(1 for r in records if r.get("decision") == InspectionResult.REVIEW.value)

    col1.metric("Total Inspections", total_cnt)
    col2.metric("Pass Rate", f"{(pass_cnt / total_cnt):.1%}" if total_cnt else "N/A")
    col3.metric("Defect Rate", f"{(reject_cnt / total_cnt):.1%}" if total_cnt else "N/A")
    col4.metric("Review Rate", f"{(review_cnt / total_cnt):.1%}" if total_cnt else "N/A")

    st.markdown("---")
    st.subheader("Recent Inspection History")
    st.dataframe(df, use_container_width=True)

    csv_data = df.to_csv(index=False)
    st.download_button(
        "Export Audit Logs (CSV)",
        data=csv_data,
        file_name=f"audit_logs_{product_id}.csv",
        mime="text/csv",
        use_container_width=True
    )


def main():
    app = get_platform_app()
    selected_product_id = render_sidebar(app)

    if not selected_product_id:
        st.title("AI Visual Inspection Platform")
        st.info("Welcome! Select an existing product from the left sidebar or create a new one to begin.")
        return

    product = render_product_header(app, selected_product_id)
    if not product:
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Dataset Management",
        "2. AI Model Training",
        "3. Test Inspection",
        "4. Live Inspect",
        "5. Audit & Analytics"
    ])

    with tab1:
        tab_dataset_management(app, selected_product_id)
    with tab2:
        tab_model_training(app, selected_product_id)
    with tab3:
        tab_test_inspection(app, selected_product_id)
    with tab4:
        tab_live_inspect(app, selected_product_id)
    with tab5:
        tab_inspection_logs(app, selected_product_id)


if __name__ == "__main__":
    main()
