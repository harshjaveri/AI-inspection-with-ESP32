"""Design system tokens, SVG line icons, and Streamlit light-theme CSS."""

from __future__ import annotations

import html
import streamlit as st

TOKENS = {
    "bg_canvas": "#F7F8FC",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "bg_lavender": "#EEF2FF",
    "bg_lavender_soft": "#F5F3FF",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "border_lavender": "#C7D2FE",
    "text_primary": "#111827",
    "text_secondary": "#334155",
    "text_muted": "#64748B",
    "indigo": "#4F46E5",
    "indigo_hover": "#4338CA",
    "purple": "#6D28D9",
    "success_fg": "#15803D",
    "success_bg": "#ECFDF5",
    "success_border": "#BBF7D0",
    "error_fg": "#B91C1C",
    "error_bg": "#FEF2F2",
    "error_border": "#FECACA",
    "warning_fg": "#B45309",
    "warning_bg": "#FFFBEB",
    "warning_border": "#FDE68A",
}

_SVG_PATHS = {
    "logo": '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z"/><circle cx="12" cy="12" r="3"/><path d="M4 4h3M20 4h-3M4 20h3M20 20h-3"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "scan": '<path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M4 16v2a2 2 0 0 0 2 2h2M16 20h2a2 2 0 0 0 2-2v-2"/><circle cx="12" cy="12" r="3"/>',
    "video": '<rect x="2" y="6" width="14" height="12" rx="2"/><path d="m16 10 6-3v10l-6-3z"/>',
    "chart": '<path d="M4 19h16"/><rect x="6" y="10" width="3" height="6" rx="0.5"/><rect x="11" y="6" width="3" height="10" rx="0.5"/><rect x="16" y="13" width="3" height="3" rx="0.5"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "scale": '<path d="M12 3v18M5 7h14M5 7l-2.5 6h5L5 7zm14 0-2.5 6h5L19 7zM8 21h8"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "box": '<path d="M12 3 4 7.5v9L12 21l8-4.5v-9L12 3z"/><path d="m4 7.5 8 4.5 8-4.5M12 12v9"/>',
    "activity": '<path d="M2 12h4l3-7 4 14 3-7h6"/>',
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return a clean inline stroke SVG icon."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["box"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(color)}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'style="display:block;flex-shrink:0;">{body}</svg>'
    )


def apply_theme() -> None:
    """Inject consistent light-theme CSS variables and component styles."""
    st.markdown(f"""
    <style>
        :root {{
            color-scheme: light;
            --vi-canvas: {TOKENS["bg_canvas"]};
            --vi-surface: {TOKENS["bg_surface"]};
            --vi-subtle: {TOKENS["bg_subtle"]};
            --vi-lavender: {TOKENS["bg_lavender"]};
            --vi-lavender-soft: {TOKENS["bg_lavender_soft"]};
            --vi-border: {TOKENS["border"]};
            --vi-border-strong: {TOKENS["border_strong"]};
            --vi-border-lavender: {TOKENS["border_lavender"]};
            --vi-text: {TOKENS["text_primary"]};
            --vi-text-sec: {TOKENS["text_secondary"]};
            --vi-muted: {TOKENS["text_muted"]};
            --vi-indigo: {TOKENS["indigo"]};
            --vi-indigo-hover: {TOKENS["indigo_hover"]};
            --vi-purple: {TOKENS["purple"]};
            --vi-ok-fg: {TOKENS["success_fg"]};
            --vi-ok-bg: {TOKENS["success_bg"]};
            --vi-ok-bd: {TOKENS["success_border"]};
            --vi-err-fg: {TOKENS["error_fg"]};
            --vi-err-bg: {TOKENS["error_bg"]};
            --vi-err-bd: {TOKENS["error_border"]};
            --vi-warn-fg: {TOKENS["warning_fg"]};
            --vi-warn-bg: {TOKENS["warning_bg"]};
            --vi-warn-bd: {TOKENS["warning_border"]};
        }}

        /* Force crisp off-white canvas and dark charcoal typography */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--vi-canvas) !important;
            color: var(--vi-text) !important;
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        }}

        [data-testid="stHeader"] {{
            background-color: transparent !important;
            border-bottom: none !important;
            height: 2.25rem !important;
        }}
        [data-testid="stAppDeployButton"], #MainMenu {{
            display: none !important;
        }}

        .block-container {{
            padding-top: 1.1rem !important;
            padding-bottom: 2.25rem !important;
            max-width: 1400px !important;
        }}

        /* Sidebar surface & spacing */
        [data-testid="stSidebar"] {{
            background-color: var(--vi-surface) !important;
            border-right: 1px solid var(--vi-border) !important;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1rem !important;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {{
            color: var(--vi-text) !important;
        }}

        /* Typography normalization */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: var(--vi-text) !important;
            letter-spacing: -0.015em;
        }}
        .stApp p, .stApp li, .stApp label, [data-testid="stWidgetLabel"] p {{
            color: var(--vi-text-sec) !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: var(--vi-muted) !important;
        }}

        /* Main Buttons */
        .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.875rem !important;
            min-height: 2.4rem !important;
            padding: 0.45rem 0.9rem !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button {{
            background-color: var(--vi-indigo) !important;
            border: 1px solid var(--vi-indigo) !important;
            color: #FFFFFF !important;
            box-shadow: 0 1px 2px rgba(79, 70, 229, 0.18) !important;
        }}
        .stButton > button[kind="primary"] p,
        [data-testid="stFormSubmitButton"] > button p {{
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button:hover {{
            background-color: var(--vi-indigo-hover) !important;
            border-color: var(--vi-indigo-hover) !important;
        }}
        .stButton > button[kind="secondary"], .stDownloadButton > button {{
            background-color: var(--vi-surface) !important;
            border: 1px solid var(--vi-border-strong) !important;
            color: var(--vi-text-sec) !important;
        }}
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {{
            background-color: var(--vi-lavender-soft) !important;
            border-color: var(--vi-indigo) !important;
            color: var(--vi-indigo) !important;
        }}
        .stButton > button[kind="secondary"]:hover p, .stDownloadButton > button:hover p {{
            color: var(--vi-indigo) !important;
        }}
        .stButton > button:focus-visible {{
            outline: 2px solid var(--vi-indigo) !important;
            outline-offset: 2px !important;
        }}

        /* Sidebar Navigation: flat left-aligned links + soft lavender active state (overrides main button styles) */
        [data-testid="stSidebar"] div.stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.55rem 0.85rem !important;
            min-height: 2.3rem !important;
            border-radius: 8px !important;
            font-size: 0.89rem !important;
            margin-bottom: 0.15rem !important;
            box-shadow: none !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: var(--vi-text-sec) !important;
            font-weight: 500 !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"] p {{
            color: var(--vi-text-sec) !important;
            font-weight: 500 !important;
            text-align: left !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {{
            background-color: var(--vi-subtle) !important;
            border-color: transparent !important;
            color: var(--vi-text) !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover p {{
            color: var(--vi-text) !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            background-color: var(--vi-lavender) !important;
            border: 1px solid var(--vi-border-lavender) !important;
            border-left: 3px solid var(--vi-indigo) !important;
            color: var(--vi-indigo) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] p {{
            color: var(--vi-indigo) !important;
            font-weight: 600 !important;
            text-align: left !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {{
            background-color: #E0E7FF !important;
            border-color: var(--vi-indigo) !important;
        }}
        [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] > button {{
            justify-content: center !important;
        }}

        /* Segmented Control active lavender state */
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background-color: var(--vi-lavender) !important;
            border-color: var(--vi-indigo) !important;
            color: var(--vi-indigo) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-checked="true"] p,
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] p {{
            color: var(--vi-indigo) !important;
        }}

        /* Consistent single-line gallery captions */
        .stApp [data-testid="stImageCaption"] {{
            font-size: 0.74rem !important;
            color: var(--vi-muted) !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            text-align: left !important;
            margin-top: 0.2rem !important;
        }}

        /* Inputs, Selectboxes, Textareas */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        textarea,
        input {{
            background-color: var(--vi-surface) !important;
            color: var(--vi-text) !important;
            border-color: var(--vi-border-strong) !important;
            border-radius: 8px !important;
        }}
        [data-baseweb="select"] > div:focus-within,
        [data-baseweb="input"] > div:focus-within {{
            border-color: var(--vi-indigo) !important;
            box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.14) !important;
        }}
        [data-baseweb="popover"], ul[role="listbox"] {{
            background-color: var(--vi-surface) !important;
            color: var(--vi-text) !important;
            border: 1px solid var(--vi-border) !important;
            border-radius: 8px !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: var(--vi-lavender) !important;
            color: var(--vi-indigo) !important;
        }}

        /* Bordered Streamlit containers -> crisp white surface cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--vi-surface) !important;
            border: 1px solid var(--vi-border) !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }}

        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: var(--vi-surface) !important;
            border: 1px solid var(--vi-border) !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary {{
            color: var(--vi-text) !important;
            font-weight: 600 !important;
        }}

        /* Native Metrics: flat inside bordered cards to avoid cards-within-cards */
        [data-testid="stMetric"] {{
            background-color: var(--vi-surface);
            border: 1px solid var(--vi-border);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"] {{
            background-color: var(--vi-canvas) !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.5rem 0.7rem !important;
            box-shadow: none !important;
        }}
        [data-testid="stMetricLabel"] p {{
            color: var(--vi-muted) !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--vi-text) !important;
            font-size: 1.35rem !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
        }}

        /* File uploader & Camera input */
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stCameraInput"] > div {{
            background-color: var(--vi-subtle) !important;
            border: 1px dashed var(--vi-border-strong) !important;
            border-radius: 10px !important;
        }}

        /* Radio cards / Horizontal pills */
        [data-testid="stRadio"] > div[role="radiogroup"] {{
            gap: 0.5rem;
        }}
        [data-testid="stRadio"] label[data-baseweb="radio"] {{
            background-color: var(--vi-surface);
            border: 1px solid var(--vi-border);
            border-radius: 8px;
            padding: 0.4rem 0.75rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
            background-color: var(--vi-lavender) !important;
            border-color: var(--vi-indigo) !important;
        }}

        /* Progress bar */
        [data-testid="stProgress"] > div > div > div > div {{
            background-color: var(--vi-indigo) !important;
        }}

        /* Segmented / Tabs fallback styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid var(--vi-border);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            color: var(--vi-muted);
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: var(--vi-lavender) !important;
            color: var(--vi-indigo) !important;
            border-bottom: 2px solid var(--vi-indigo) !important;
        }}

        /* Custom Design System Components */
        .vi-brand {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.25rem 0.25rem 0.85rem 0.25rem;
            border-bottom: 1px solid var(--vi-border);
            margin-bottom: 0.75rem;
        }}
        .vi-brand-mark {{
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background-color: var(--vi-lavender);
            border: 1px solid var(--vi-border-lavender);
            color: var(--vi-indigo);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .vi-brand-title {{
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--vi-text);
            line-height: 1.2;
        }}
        .vi-brand-sub {{
            font-size: 0.75rem;
            color: var(--vi-muted);
            margin-top: 1px;
        }}
        .vi-nav-label {{
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--vi-muted);
            margin: 0.35rem 0 0.45rem 0.15rem;
        }}

        .vi-topbar {{
            background-color: var(--vi-surface);
            border: 1px solid var(--vi-border);
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            margin-bottom: 1rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .vi-topbar-title {{
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--vi-text);
            line-height: 1.25;
            margin: 0;
        }}
        .vi-topbar-sub {{
            font-size: 0.84rem;
            color: var(--vi-muted);
            margin-top: 0.2rem;
        }}
        .vi-topbar-pills {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }}

        .vi-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.26rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid var(--vi-border);
            background-color: var(--vi-subtle);
            color: var(--vi-text-sec);
            white-space: nowrap;
        }}
        .vi-badge-indigo {{
            background-color: var(--vi-lavender);
            border-color: var(--vi-border-lavender);
            color: var(--vi-indigo);
        }}
        .vi-badge-success {{
            background-color: var(--vi-ok-bg);
            border-color: var(--vi-ok-bd);
            color: var(--vi-ok-fg);
        }}
        .vi-badge-error {{
            background-color: var(--vi-err-bg);
            border-color: var(--vi-err-bd);
            color: var(--vi-err-fg);
        }}
        .vi-badge-warning {{
            background-color: var(--vi-warn-bg);
            border-color: var(--vi-warn-bd);
            color: var(--vi-warn-fg);
        }}

        .vi-kpi-card {{
            background-color: var(--vi-surface);
            border: 1px solid var(--vi-border);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .vi-kpi-icon {{
            width: 38px;
            height: 38px;
            border-radius: 9px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            border: 1px solid var(--vi-border);
            background-color: var(--vi-lavender);
            color: var(--vi-indigo);
        }}
        .vi-kpi-icon.success {{
            background-color: var(--vi-ok-bg);
            border-color: var(--vi-ok-bd);
            color: var(--vi-ok-fg);
        }}
        .vi-kpi-icon.error {{
            background-color: var(--vi-err-bg);
            border-color: var(--vi-err-bd);
            color: var(--vi-err-fg);
        }}
        .vi-kpi-icon.warning {{
            background-color: var(--vi-warn-bg);
            border-color: var(--vi-warn-bd);
            color: var(--vi-warn-fg);
        }}
        .vi-kpi-value {{
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--vi-text);
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .vi-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--vi-muted);
            margin-top: 0.15rem;
        }}
        .vi-kpi-sub {{
            font-size: 0.72rem;
            color: var(--vi-muted);
            margin-top: 0.1rem;
        }}

        .vi-section-head {{
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--vi-text);
            margin-bottom: 0.15rem;
        }}
        .vi-section-sub {{
            font-size: 0.8rem;
            color: var(--vi-muted);
            margin-bottom: 0.65rem;
        }}

        .vi-verdict-box {{
            border-radius: 10px;
            padding: 0.85rem 1rem;
            border: 1px solid var(--vi-border);
            margin-bottom: 0.75rem;
        }}
        .vi-verdict-pass {{
            background-color: var(--vi-ok-bg);
            border-color: var(--vi-ok-bd);
            color: var(--vi-ok-fg);
        }}
        .vi-verdict-reject {{
            background-color: var(--vi-err-bg);
            border-color: var(--vi-err-bd);
            color: var(--vi-err-fg);
        }}
        .vi-verdict-review {{
            background-color: var(--vi-warn-bg);
            border-color: var(--vi-warn-bd);
            color: var(--vi-warn-fg);
        }}
        .vi-verdict-title {{
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: 0.01em;
        }}
        .vi-verdict-meta {{
            font-size: 0.78rem;
            opacity: 0.9;
            margin-top: 0.2rem;
        }}

        .vi-check-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.45rem 0.1rem;
            border-bottom: 1px solid var(--vi-border);
            background-color: transparent;
            font-size: 0.82rem;
        }}
        .vi-check-row:last-of-type {{
            border-bottom: none;
            margin-bottom: 0.35rem;
        }}

        .vi-fsm-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.45rem;
            margin-top: 0.6rem;
        }}
        .vi-fsm-step {{
            border: 1px solid var(--vi-border);
            background-color: var(--vi-subtle);
            color: var(--vi-muted);
            border-radius: 8px;
            padding: 0.45rem 0.5rem;
            text-align: center;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .vi-fsm-step.active {{
            background-color: var(--vi-lavender);
            border-color: var(--vi-indigo);
            color: var(--vi-indigo);
        }}

        .vi-cm-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem;
            margin-top: 0.4rem;
        }}
        .vi-cm-cell {{
            border-radius: 8px;
            padding: 0.55rem 0.65rem;
            border: 1px solid var(--vi-border);
            background-color: var(--vi-subtle);
        }}
        .vi-cm-cell.good {{
            background-color: var(--vi-ok-bg);
            border-color: var(--vi-ok-bd);
        }}
        .vi-cm-cell.err {{
            background-color: var(--vi-err-bg);
            border-color: var(--vi-err-bd);
        }}

        .vi-stream-frame {{
            width: 100%;
            border-radius: 10px;
            border: 1px solid var(--vi-border-strong);
            background-color: #0F172A;
            display: block;
        }}

        @media (max-width: 768px) {{
            .vi-fsm-strip {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
    </style>
    """, unsafe_allow_html=True)
