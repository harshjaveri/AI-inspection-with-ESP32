"""Section 5: Audit Logs & Inspection Analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from models.enums import InspectionResult
from ui.components import render_kpi_grid, render_section_heading


def render_audit_analytics(app, product_id: str) -> None:
    records = app.inspection_logger.get_inspections(product_id=product_id, limit=200)

    if not records:
        with st.container(border=True):
            render_section_heading("Audit History", "No inspection logs recorded yet for this product")
            st.info("Run single-image verification in Test Inspection or enable auto-logging during Live Inspection.")
            if st.button("Refresh Audit Logs", key=f"refresh_empty_{product_id}"):
                st.rerun()
        return

    total_cnt = len(records)
    pass_cnt = sum(1 for r in records if r.get("decision") == InspectionResult.PASS.value)
    reject_cnt = sum(
        1 for r in records
        if r.get("decision") in (InspectionResult.REJECT.value, InspectionResult.DEFECT.value)
    )
    review_cnt = sum(1 for r in records if r.get("decision") == InspectionResult.REVIEW.value)

    render_kpi_grid([
        {
            "label": "Total Inspections",
            "value": total_cnt,
            "subtext": "Most recent 200 records max",
            "icon": "activity",
            "tone": "indigo",
        },
        {
            "label": "Pass Rate",
            "value": f"{(pass_cnt / total_cnt):.1%}",
            "subtext": f"{pass_cnt} passed items",
            "icon": "check",
            "tone": "success",
        },
        {
            "label": "Defect Rate",
            "value": f"{(reject_cnt / total_cnt):.1%}",
            "subtext": f"{reject_cnt} rejected items",
            "icon": "alert",
            "tone": "error",
        },
        {
            "label": "Review Rate",
            "value": f"{(review_cnt / total_cnt):.1%}",
            "subtext": f"{review_cnt} uncertain items",
            "icon": "scale",
            "tone": "warning",
        },
    ])

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    rows = []
    for r in records:
        pred = r.get("prediction") or {}
        bad_prob = pred.get("probabilities", {}).get("BAD", 0.0) if isinstance(pred, dict) else 0.0
        conf = pred.get("confidence", 0.0) if isinstance(pred, dict) else 0.0
        rows.append({
            "Record ID": str(r.get("inspection_id", ""))[:8],
            "Timestamp": str(r.get("timestamp", ""))[:19].replace("T", " "),
            "Model": str(r.get("model_id", "")),
            "Verdict": r.get("decision", ""),
            "Defect Score": f"{bad_prob:.2%}",
            "Confidence": f"{conf:.2%}",
            "Notes": r.get("review_notes", "") or "-",
        })

    df = pd.DataFrame(rows)

    with st.container(border=True):
        h1, h2, h3 = st.columns([2.2, 1.0, 0.9], gap="medium", vertical_alignment="center")
        with h1:
            render_section_heading("Recent Inspection History", "Filter records by verdict or export full table")
        with h2:
            verdict_filter = st.selectbox(
                "Filter Verdict",
                ["ALL", "PASS", "REJECT", "REVIEW"],
                key=f"audit_filter_{product_id}",
                label_visibility="collapsed",
            )
        with h3:
            if st.button("Refresh Audit Logs", use_container_width=True, key=f"audit_refresh_{product_id}"):
                st.rerun()

        filtered_df = df if verdict_filter == "ALL" else df[df["Verdict"] == verdict_filter]
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        dl_col, _ = st.columns([1.2, 2.8])
        with dl_col:
            csv_data = filtered_df.to_csv(index=False)
            st.download_button(
                "Export Audit Logs (CSV)",
                data=csv_data,
                file_name=f"audit_logs_{product_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )
