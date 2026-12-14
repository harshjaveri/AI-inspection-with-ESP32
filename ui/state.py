"""Shared cached Streamlit resources and validation cache helpers."""

from __future__ import annotations

import threading
import streamlit as st

from app_factory import create_app


@st.cache_resource
def get_platform_app():
    """Initialize composition root once per process."""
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
