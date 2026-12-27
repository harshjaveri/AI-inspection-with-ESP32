"""Streamlit Web Application for the Visual Inspection AI Platform."""

from __future__ import annotations

import streamlit as st

from models.enums import ModelStatus
from ui.components import render_top_header
from ui.sections import (
    render_audit_analytics,
    render_dataset_management,
    render_live_inspection,
    render_model_training,
    render_test_inspection,
)
from ui.state import (
    get_cached_validation,
    get_inference_lock,
    get_platform_app,
    get_shared_hardware_hub,
)
from ui.theme import apply_theme, svg_icon

st.set_page_config(
    page_title="Visual Inspection AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_SECTIONS = [
    ("dataset", "Dataset Management", "Upload GOOD/BAD examples, capture samples, and review dataset balance."),
    ("training", "AI Model Training", "Validate data, train classifiers, anomaly models or YOLO detectors, and tune thresholds."),
    ("test", "Test Inspection", "Verify single images with defect probabilities, heatmaps, and auditor overrides."),
    ("live", "Live Inspection", "Stream high-FPS USB camera inspection synchronized with the ESP32 conveyor."),
    ("audit", "Audit & Analytics", "Inspect historical verdicts, filter results, and export CSV audit logs."),
]


def render_sidebar(app) -> tuple[str, str | None]:
    """Render sidebar branding, active section navigation, and product workspace controls."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="vi-brand">
                <div class="vi-brand-mark">{svg_icon("logo", size=19, color="#4F46E5")}</div>
                <div>
                    <div class="vi-brand-title">Visual Inspection AI</div>
                    <div class="vi-brand-sub">Industrial Quality Control</div>
                </div>
            </div>
            <div class="vi-nav-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        if "active_section" not in st.session_state:
            st.session_state["active_section"] = "dataset"
        active_key = st.session_state["active_section"]

        for sec_key, sec_label, _ in NAV_SECTIONS:
            btn_type = "primary" if active_key == sec_key else "secondary"
            if st.button(sec_label, key=f"nav_{sec_key}", type=btn_type, use_container_width=True):
                if active_key != sec_key:
                    st.session_state["active_section"] = sec_key
                    st.rerun()

        st.markdown("<div style='height:0.65rem;border-top:1px solid var(--vi-border);margin-top:0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vi-nav-label">Product Workspace</div>', unsafe_allow_html=True)

        products = app.product_mgr.list_products()
        product_options = {p.name: p.id for p in products}

        if not products:
            st.info("No products created yet. Create a product below.")
            selected_product_id = None
        else:
            selected_product_name = st.selectbox(
                "Active Product Profile",
                options=list(product_options.keys()),
                key="product_selector",
            )
            selected_product_id = product_options[selected_product_name]

        with st.expander("Create New Product", expanded=(not products)):
            with st.form("new_product_form", clear_on_submit=True):
                new_name = st.text_input("Product Name", placeholder="e.g. Metal Washer, PCB Board")
                new_desc = st.text_area("Description", placeholder="Optional inspection specs...", height=68)
                submitted = st.form_submit_button("Create Product", use_container_width=True)
                if submitted and new_name.strip():
                    try:
                        p = app.product_mgr.create_product(name=new_name.strip(), description=new_desc.strip())
                        st.success(f"Product '{p.name}' created.")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

    return st.session_state["active_section"], selected_product_id


def main() -> None:
    apply_theme()
    app = get_platform_app()
    active_section, selected_product_id = render_sidebar(app)

    if not selected_product_id:
        st.title("Visual Inspection AI")
        st.info("Select an existing product from the left sidebar or create a new product profile to begin.")
        return

    product = app.product_mgr.get_product(selected_product_id)
    if not product:
        st.error("Product profile not found.")
        return

    ds_summary = app.dataset_mgr.get_dataset_summary(selected_product_id)
    validation = get_cached_validation(app, selected_product_id, ds_summary)
    models = app.model_registry.list_models(selected_product_id)
    trained_models = [m for m in models if m.status in (ModelStatus.READY, ModelStatus.TRAINED)]
    latest_model_id = trained_models[0].model_id if trained_models else None

    sec_meta = {k: (title, sub) for k, title, sub in NAV_SECTIONS}
    page_title, page_sub = sec_meta.get(active_section, NAV_SECTIONS[0][1:])

    render_top_header(
        title=page_title,
        subtitle=product.description or page_sub,
        product_name=product.name,
        dataset_status=validation.status.value,
        is_trainable=validation.is_trainable,
        model_count=len(trained_models),
        active_model_id=latest_model_id,
    )

    if active_section == "dataset":
        render_dataset_management(app, selected_product_id, ds_summary, validation)
    elif active_section == "training":
        render_model_training(app, selected_product_id, ds_summary, validation, get_cached_validation)
    elif active_section == "test":
        render_test_inspection(app, selected_product_id, get_inference_lock)
    elif active_section == "live":
        render_live_inspection(app, selected_product_id)
    elif active_section == "audit":
        render_audit_analytics(app, selected_product_id)


if __name__ == "__main__":
    main()
