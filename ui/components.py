"""Reusable UI components shared across all sections."""

from __future__ import annotations

import html
from typing import Iterable
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import streamlit as st

from ui.theme import svg_icon


def create_heatmap_overlay(pil_image: Image.Image, heatmap_arr: np.ndarray) -> Image.Image:
    """Create a blended color heatmap overlay for visual defect localization."""
    h_min, h_max = float(heatmap_arr.min()), float(heatmap_arr.max())
    norm_heat = (heatmap_arr - h_min) / max(h_max - h_min, 1e-6)
    colored = cm.jet(norm_heat)[:, :, :3]
    colored = (colored * 255).astype(np.uint8)
    heat_pil = Image.fromarray(colored).resize(pil_image.size, Image.Resampling.BILINEAR)
    return Image.blend(pil_image.convert("RGB"), heat_pil, alpha=0.45)


def badge_html(label: str, tone: str = "neutral") -> str:
    """Render an inline pill badge (tones: neutral, indigo, success, error, warning)."""
    cls_map = {
        "neutral": "vi-badge",
        "indigo": "vi-badge vi-badge-indigo",
        "success": "vi-badge vi-badge-success",
        "error": "vi-badge vi-badge-error",
        "warning": "vi-badge vi-badge-warning",
    }
    cls = cls_map.get(tone, "vi-badge")
    return f'<span class="{cls}">{html.escape(str(label))}</span>'


def render_top_header(
    title: str,
    subtitle: str,
    product_name: str,
    dataset_status: str,
    is_trainable: bool,
    model_count: int,
    active_model_id: str | None = None,
) -> None:
    """Render the consistent main-workspace page header."""
    ds_tone = "success" if is_trainable else "warning"
    model_tone = "indigo" if model_count > 0 else "neutral"
    model_text = f"Active: {active_model_id}" if active_model_id else f"{model_count} Model(s)"

    pills = (
        badge_html(f"Product: {product_name}", "indigo")
        + badge_html(f"Dataset: {dataset_status.upper()}", ds_tone)
        + badge_html(model_text if model_count > 0 else "No Model Trained", model_tone)
    )
    st.markdown(
        f"""
        <div class="vi-topbar">
            <div>
                <div class="vi-topbar-title">{html.escape(title)}</div>
                <div class="vi-topbar-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="vi-topbar-pills">{pills}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: Iterable[dict]) -> None:
    """
    Render a row of compact KPI summary cards.
    Each card dict supports: label, value, subtext (optional), icon, tone (indigo/success/error/warning).
    """
    items = list(cards)
    if not items:
        return
    cols = st.columns(len(items), gap="medium")
    for col, item in zip(cols, items):
        tone = item.get("tone", "indigo")
        icon_name = item.get("icon", "box")
        subtext = item.get("subtext", "")
        sub_html = f'<div class="vi-kpi-sub">{html.escape(str(subtext))}</div>' if subtext else ""
        with col:
            st.markdown(
                f"""
                <div class="vi-kpi-card">
                    <div class="vi-kpi-icon {html.escape(tone)}">
                        {svg_icon(icon_name, size=18)}
                    </div>
                    <div>
                        <div class="vi-kpi-value">{html.escape(str(item["value"]))}</div>
                        <div class="vi-kpi-label">{html.escape(str(item["label"]))}</div>
                        {sub_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render clean section title + muted helper text."""
    sub_html = f'<div class="vi-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="vi-section-head">{html.escape(title)}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def render_confusion_matrix(cm_data: list[list[int]]) -> None:
    """Render a compact 2x2 confusion matrix grid ([[TN, FP], [FN, TP]])."""
    if not cm_data or len(cm_data) != 2 or len(cm_data[0]) != 2 or len(cm_data[1]) != 2:
        return
    tn, fp = cm_data[0]
    fn, tp = cm_data[1]
    st.markdown(
        f"""
        <div class="vi-cm-grid">
            <div class="vi-cm-cell good">
                <div style="font-size:0.72rem;color:var(--vi-ok-fg);font-weight:600;">True Negative (GOOD)</div>
                <div style="font-size:1.15rem;font-weight:700;color:var(--vi-text);">{tn}</div>
            </div>
            <div class="vi-cm-cell err">
                <div style="font-size:0.72rem;color:var(--vi-err-fg);font-weight:600;">False Positive</div>
                <div style="font-size:1.15rem;font-weight:700;color:var(--vi-text);">{fp}</div>
            </div>
            <div class="vi-cm-cell err">
                <div style="font-size:0.72rem;color:var(--vi-err-fg);font-weight:600;">False Negative</div>
                <div style="font-size:1.15rem;font-weight:700;color:var(--vi-text);">{fn}</div>
            </div>
            <div class="vi-cm-cell good">
                <div style="font-size:0.72rem;color:var(--vi-ok-fg);font-weight:600;">True Positive (BAD)</div>
                <div style="font-size:1.15rem;font-weight:700;color:var(--vi-text);">{tp}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
