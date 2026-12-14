"""Section 1: Dataset Collection & Management."""

from __future__ import annotations

import hashlib
import time
from PIL import Image
import streamlit as st

from ui.components import render_kpi_grid, render_section_heading


def render_dataset_management(app, product_id: str, ds_summary, validation) -> None:
    render_kpi_grid([
        {
            "label": "Good Images",
            "value": ds_summary.good_count,
            "subtext": "Flawless samples",
            "icon": "check",
            "tone": "success",
        },
        {
            "label": "Bad Images",
            "value": ds_summary.bad_count,
            "subtext": "Defective samples",
            "icon": "alert",
            "tone": "error",
        },
        {
            "label": "Class Balance",
            "value": f"{validation.class_balance_ratio:.2f}",
            "subtext": "Target ratio >= 0.33",
            "icon": "scale",
            "tone": "indigo",
        },
        {
            "label": "Duplicates",
            "value": validation.duplicate_count,
            "subtext": f"{validation.invalid_file_count} unreadable files",
            "icon": "copy",
            "tone": "success" if validation.duplicate_count == 0 else "warning",
        },
    ])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Upload GOOD and BAD samples side-by-side
    col_g, col_b = st.columns(2, gap="medium")
    with col_g:
        with st.container(border=True):
            render_section_heading("Upload GOOD Examples", "Flawless reference parts for training")
            good_files = st.file_uploader(
                "Upload Flawless Images",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key=f"good_uploader_{product_id}",
                label_visibility="collapsed",
            )
            if good_files:
                if st.button(f"Save {len(good_files)} GOOD Images", key=f"save_good_{product_id}", type="primary", use_container_width=True):
                    count = 0
                    for f in good_files:
                        img = Image.open(f)
                        app.dataset_mgr.add_image(product_id, "good", img, f.name)
                        count += 1
                    st.success(f"Added {count} GOOD images.")
                    st.rerun()

    with col_b:
        with st.container(border=True):
            render_section_heading("Upload BAD Examples", "Defective samples for binary classification")
            bad_files = st.file_uploader(
                "Upload Defective Images",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key=f"bad_uploader_{product_id}",
                label_visibility="collapsed",
            )
            if bad_files:
                if st.button(f"Save {len(bad_files)} BAD Images", key=f"save_bad_{product_id}", type="primary", use_container_width=True):
                    count = 0
                    for f in bad_files:
                        img = Image.open(f)
                        app.dataset_mgr.add_image(product_id, "bad", img, f.name)
                        count += 1
                    st.success(f"Added {count} BAD images.")
                    st.rerun()

    # Optional Webcam Sample Capture & Synthetic Sample Generator
    with st.expander("Capture Training Images with Webcam", expanded=False):
        enable_ds_cam = st.checkbox(
            "Enable Browser Webcam Capture (disable before using Live Inspection)",
            value=False,
            key=f"enable_ds_cam_{product_id}",
        )
        c1, c2 = st.columns([1, 1], gap="medium")
        with c1:
            cam_label = st.radio(
                "Select image classification label:",
                ["GOOD (Flawless item)", "BAD (Defective item)"],
                horizontal=True,
                key=f"ds_cam_lbl_{product_id}",
            )
            target_label = "good" if "GOOD" in cam_label else "bad"
            cam_file = (
                st.camera_input("Snap image using webcam", key=f"ds_camera_input_{product_id}")
                if enable_ds_cam
                else None
            )

        with c2:
            if not enable_ds_cam:
                st.info("Enable webcam capture on the left when collecting sample photos directly in the browser.")
            elif cam_file is not None:
                raw_bytes = cam_file.getvalue()
                cam_hash = hashlib.md5(raw_bytes).hexdigest()
                img_preview = Image.open(cam_file)
                st.image(img_preview, caption=f"Ready to save as {target_label.upper()}", use_container_width=True)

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
                        st.success(f"Saved {target_label.upper()} image to dataset.")
                        st.rerun()

                if b2.button("Retake / Discard", use_container_width=True):
                    if cam_hash in saved_hashes:
                        saved_hashes.remove(cam_hash)
                    st.info("Ready for next capture.")
                    st.rerun()

    with st.expander("Quick Test: Generate Synthetic Sample Dataset", expanded=False):
        st.caption("Generate synthetic washer/disk images for rapid pipeline verification.")
        c1, c2, c3 = st.columns([2, 2, 3], gap="medium")
        synth_good = c1.number_input("GOOD count", min_value=5, max_value=100, value=20, key=f"synth_g_{product_id}")
        synth_bad = c2.number_input("BAD count", min_value=5, max_value=100, value=20, key=f"synth_b_{product_id}")
        with c3:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Generate Synthetic Dataset", key=f"gen_synth_{product_id}", use_container_width=True):
                with st.spinner("Generating synthetic product images..."):
                    from scripts.generate_synthetic_dataset import generate_dataset_for_product
                    generate_dataset_for_product(app, product_id, synth_good, synth_bad)
                    st.success("Synthetic dataset generated successfully.")
                    st.rerun()

    # Dataset Image Gallery
    with st.container(border=True):
        gal_h1, gal_h2 = st.columns([2, 1], vertical_alignment="center")
        with gal_h1:
            render_section_heading("Dataset Image Gallery", "Preview recent uploaded or captured samples")
        with gal_h2:
            category = st.segmented_control(
                "Filter Category",
                options=["ALL", "GOOD", "BAD"],
                default="ALL",
                selection_mode="single",
                key=f"filter_cat_{product_id}",
                label_visibility="collapsed",
            ) or "ALL"

        if category == "ALL":
            images = [("GOOD", p) for p in app.dataset_mgr.list_images(product_id, "good")] + \
                     [("BAD", p) for p in app.dataset_mgr.list_images(product_id, "bad")]
        else:
            images = [(category, p) for p in app.dataset_mgr.list_images(product_id, category.lower())]

        if not images:
            st.info("No images uploaded for this category yet.")
        else:
            cols = st.columns(6, gap="small")
            for idx, (lbl, img_path) in enumerate(images[:24]):
                with cols[idx % 6]:
                    try:
                        img = Image.open(img_path)
                        st.image(img, caption=f"{lbl}: {img_path.name[:12]}", use_container_width=True)
                        if st.button("Remove", key=f"del_{img_path.name}_{idx}", use_container_width=True):
                            app.dataset_mgr.remove_images(product_id, lbl.lower(), [img_path.name])
                            st.rerun()
                    except Exception:
                        st.error(f"Error loading {img_path.name}")

            if len(images) > 24:
                st.caption(f"Showing first 24 of {len(images)} images.")
