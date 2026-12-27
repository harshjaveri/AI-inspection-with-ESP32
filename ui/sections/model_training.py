"""Section 2: AI Model Training & Registry Calibration."""

from __future__ import annotations

import html
import time
from pathlib import Path
import matplotlib.pyplot as plt
import streamlit as st

from models.enums import ModelStatus
from ui.components import (
    badge_html,
    render_confusion_matrix,
    render_kpi_grid,
    render_section_heading,
)


def _plot_loss_chart(loss_history: list[float], val_loss_history: list[float], ylabel: str) -> None:
    """Render a crisp light-theme loss curve from real recorded training history."""
    fig, ax = plt.subplots(figsize=(6.4, 2.75), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    epochs = list(range(1, len(loss_history) + 1))
    ax.plot(epochs, loss_history, color="#4F46E5", linewidth=2.2, marker="o", markersize=4, label="Train Loss")
    if val_loss_history and len(val_loss_history) == len(loss_history):
        ax.plot(epochs, val_loss_history, color="#9333EA", linewidth=2.0, linestyle="--", marker="s", markersize=3.8, label="Val Loss")

    ax.set_xlabel("Epoch", fontsize=9, color="#475569")
    ax.set_ylabel(ylabel, fontsize=9, color="#475569")
    ax.grid(True, linestyle="-", linewidth=0.6, color="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#64748B", labelsize=8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _render_yolo_mode(app, product_id: str) -> str:
    """Pick item/defect mode; defect mode also accepts YOLO label uploads."""
    choice = st.radio(
        "What should YOLO box?",
        ["Whole product, good or bad (automatic boxes)", "The defects themselves (needs hand-drawn boxes)"],
        horizontal=True,
        key=f"yolo_mode_{product_id}",
    )
    if choice.startswith("Whole"):
        return "item"

    labels_dir = app.dataset_mgr.file_storage.get_product_root(product_id) / "labels"
    uploads = st.file_uploader(
        "YOLO label files for the BAD images, plus classes.txt",
        type=["txt"], accept_multiple_files=True, key=f"yolo_labels_{product_id}",
    )
    if uploads:
        labels_dir.mkdir(parents=True, exist_ok=True)
        for up in uploads:
            (labels_dir / Path(up.name).name).write_bytes(up.getvalue())
    bad = {p.stem for p in app.dataset_mgr.list_images(product_id, "bad")}
    have = {p.stem for p in labels_dir.glob("*.txt")} if labels_dir.exists() else set()
    st.caption(f"Labelled BAD images: {len(bad & have)}/{len(bad)} | classes.txt: {'found' if 'classes' in have else 'missing'}")
    return "defect"


def render_model_training(app, product_id: str, ds_summary, validation, get_cached_validation) -> None:
    render_kpi_grid([
        {
            "label": "Good Images",
            "value": ds_summary.good_count,
            "subtext": "Nominal training pool",
            "icon": "check",
            "tone": "success",
        },
        {
            "label": "Bad Images",
            "value": ds_summary.bad_count,
            "subtext": "Defect training pool",
            "icon": "alert",
            "tone": "error",
        },
        {
            "label": "Class Balance",
            "value": f"{validation.class_balance_ratio:.2f}",
            "subtext": "Valid when >= 0.33",
            "icon": "scale",
            "tone": "indigo",
        },
        {
            "label": "Duplicates",
            "value": validation.duplicate_count,
            "subtext": "MD5 exact hash check",
            "icon": "copy",
            "tone": "success" if validation.duplicate_count == 0 else "warning",
        },
    ])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    models = app.model_registry.list_models(product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]

    # Main Analytical Row: Training Metrics/Curve (Left) + Model Status & Calibration (Right)
    col_chart, col_status = st.columns([1.75, 1.0], gap="medium")

    selected_m = None
    with col_chart:
        with st.container(border=True):
            render_section_heading("Training Progress & Evaluation", "Measured convergence and held-out test metrics")
            if not trained_models:
                st.info("No trained models saved for this product yet. Configure parameters below and start training.")
            else:
                model_dict = {
                    f"{m.model_id} [{getattr(m, 'model_type', 'classifier').upper()}]": m
                    for m in trained_models
                }
                sel_m_name = st.selectbox(
                    "Select Trained Model",
                    list(model_dict.keys()),
                    index=0,
                    key=f"tune_m_sel_{product_id}",
                )
                selected_m = model_dict[sel_m_name]
                m_metrics = selected_m.metrics

                if m_metrics and getattr(m_metrics, "loss_history", None):
                    _plot_loss_chart(m_metrics.loss_history, getattr(m_metrics, "val_loss_history", []),
                                     "Box + Class + DFL Loss" if selected_m.model_type == "yolo" else "Cross-Entropy Loss")
                else:
                    st.caption("Loss curve history is not stored for this model type or checkpoint.")

                if m_metrics:
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Accuracy", f"{m_metrics.accuracy:.2%}")
                    mc2.metric("Precision", f"{m_metrics.precision:.2%}")
                    mc3.metric("Recall", f"{m_metrics.recall:.2%}")
                    mc4, mc5, mc6 = st.columns(3)
                    mc4.metric("F1 Score", f"{m_metrics.f1_score:.4f}")
                    mc5.metric("ROC-AUC", f"{getattr(m_metrics, 'roc_auc', 0.0):.4f}")
                    if m_metrics.map50 is not None:
                        mc6.metric("Box mAP50", f"{m_metrics.map50:.4f}")
                    render_confusion_matrix(m_metrics.confusion_matrix)

    with col_status:
        with st.container(border=True):
            render_section_heading("Model Status & Threshold", "Deployment readiness and defect cutoff")
            if selected_m is not None:
                m_type = getattr(selected_m, "model_type", "classifier").upper()
                backbone_name = getattr(selected_m.training_config, "backbone", "resnet18") if selected_m.training_config else "resnet18"
                created_str = str(selected_m.created_at)[:16].replace("T", " ")
                acc_str = f"{selected_m.metrics.accuracy:.2%}" if selected_m.metrics else "N/A"
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;margin:0.35rem 0 0.65rem 0;">
                        {badge_html(selected_m.status.value, "success")}
                        <span style="font-size:0.78rem;color:var(--vi-muted);font-weight:600;">{html.escape(m_type)} · {html.escape(backbone_name)}</span>
                    </div>
                    <div style="font-size:0.84rem;color:var(--vi-text-sec);margin-bottom:0.65rem;">
                        <div><strong>Version:</strong> {html.escape(selected_m.model_id)}</div>
                        <div><strong>Test Accuracy:</strong> {html.escape(acc_str)}</div>
                        <div><strong>Last Trained:</strong> {html.escape(created_str)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                new_thresh = st.slider(
                    "Calibrate Decision Threshold",
                    0.05, 0.95, float(selected_m.threshold), 0.05,
                    key=f"slider_th_{selected_m.model_id}",
                )
                if st.button("Save New Threshold", key=f"save_th_{selected_m.model_id}", use_container_width=True):
                    app.product_mgr.update_model_threshold(product_id, selected_m.model_id, new_thresh)
                    st.success("Decision threshold updated.")
                    st.rerun()
            else:
                st.markdown(badge_html("NOT TRAINED", "neutral"), unsafe_allow_html=True)
                st.caption("Train a classifier or anomaly model below to enable threshold calibration.")

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            render_section_heading("Dataset Validation Audit")
            for check in validation.checks:
                tone = "success" if check["passed"] else ("warning" if check["severity"] == "warning" else "error")
                lbl = "PASS" if check["passed"] else ("WARN" if check["severity"] == "warning" else "FAIL")
                st.markdown(
                    f"""
                    <div class="vi-check-row">
                        <span><strong>{html.escape(check['name'])}</strong>: {html.escape(check['message'])}</span>
                        {badge_html(lbl, tone)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if st.button("Re-validate Dataset", key=f"reval_{product_id}", use_container_width=True):
                get_cached_validation(app, product_id, ds_summary, force=True)
                st.rerun()

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Bottom Training Configuration Card
    with st.container(border=True):
        render_section_heading("Select Training Algorithm", "Choose supervised defect classification or GOOD-only anomaly modeling")
        model_type_choice = st.radio(
            "Choose Model Architecture:",
            [
                "Supervised Binary Classifier (Requires both GOOD and BAD images)",
                "Small-Data Anomaly Detector (PatchCore/PaDiM — Learns from GOOD images only)",
                "YOLO Object Detector (Finds and boxes each product or defect)",
            ],
            horizontal=True,
            key=f"m_arch_choice_{product_id}",
            label_visibility="collapsed",
        )
        is_anomaly_mode = "Anomaly" in model_type_choice
        is_yolo_mode = "YOLO" in model_type_choice

        if not is_anomaly_mode and not validation.is_trainable:
            st.error(f"Cannot start supervised training: {validation.rejection_reason}")
            st.info("If you only have GOOD images, switch to Small-Data Anomaly Detector above.")
            return

        if is_anomaly_mode and ds_summary.good_count < 3:
            st.error(f"Anomaly detector requires at least 3 GOOD images. Found {ds_summary.good_count}.")
            return

        if is_yolo_mode:
            yolo_mode = _render_yolo_mode(app, product_id)
            col1, col2, col3, col4 = st.columns(4, gap="medium")
            backbone = col1.selectbox("YOLO Weights", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"], key=f"yw_{product_id}")
            epochs = col2.slider("Training Epochs", 10, 200, 50, 10, key=f"yep_{product_id}")
            batch_size = col3.select_slider("Batch Size", options=[4, 8, 16, 32], value=8, key=f"ybs_{product_id}")
            image_size = col4.select_slider("Image Size", options=[320, 480, 640], value=640, key=f"yis_{product_id}")
        elif is_anomaly_mode:
            col1, col2, col3 = st.columns(3, gap="medium")
            with col1:
                backbone = st.selectbox(
                    "Backbone Network",
                    ["resnet18", "efficientnet_b0", "mobilenetv3_small_100"],
                    key=f"bb_select_{product_id}",
                )
            with col2:
                anomaly_thresh = st.slider("Anomaly Reject Threshold", 0.10, 0.90, 0.50, 0.05, key=f"anom_th_{product_id}")
                epochs = 1
            with col3:
                batch_size = st.select_slider("Batch Size", options=[4, 8, 16, 32], value=8, key=f"bs_{product_id}")
        else:
            col1, col2, col3, col4, col5 = st.columns(5, gap="medium")
            with col1:
                backbone = st.selectbox(
                    "Backbone Network",
                    ["resnet18", "efficientnet_b0", "mobilenetv3_small_100"],
                    key=f"bb_select_{product_id}",
                )
            with col2:
                epochs = st.slider("Training Epochs", min_value=5, max_value=50, value=15, step=5, key=f"ep_{product_id}")
            with col3:
                batch_size = st.select_slider("Batch Size", options=[4, 8, 16, 32], value=8, key=f"bs_{product_id}")
            with col4:
                lr = st.select_slider("Learning Rate", options=[0.01, 0.003, 0.001, 0.0003], value=0.001, key=f"lr_{product_id}")
            with col5:
                train_ratio = st.slider(
                    "Train / Test Split",
                    min_value=50,
                    max_value=90,
                    value=80,
                    step=5,
                    format="%d%%",
                    help="Ratio of images for training vs testing (e.g. 80% Train, 20% Test)",
                    key=f"split_ratio_{product_id}",
                )

        btn_label = "Train Anomaly Detector (GOOD-only)" if is_anomaly_mode else "Start Training Binary Classifier"
        if is_yolo_mode:
            btn_label = "Start Training YOLO Detector"
        if st.button(btn_label, use_container_width=True, type="primary", key=f"train_btn_{product_id}"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def on_progress(stage: str, progress: float, message: str):
                progress_bar.progress(min(1.0, max(0.0, float(progress))))
                status_text.markdown(f"**[{stage.upper()}]** {message}")

            with st.spinner("Training local inspection model..."):
                t_start = time.time()
                try:
                    if is_yolo_mode:
                        model_info = app.training_engine.train_yolo(
                            product_id=product_id,
                            mode=yolo_mode,
                            weights=backbone,
                            epochs=epochs,
                            image_size=image_size,
                            batch_size=batch_size,
                            progress_callback=on_progress,
                        )
                        preview = ds_summary.good_dir.parent / "yolo_dataset" / "autolabel_preview.jpg"
                        if yolo_mode == "item" and preview.exists():
                            st.image(str(preview), caption="Check these automatic boxes. Wrong boxes mean a wrong model.")
                    elif is_anomaly_mode:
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
                            progress_callback=on_progress,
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
