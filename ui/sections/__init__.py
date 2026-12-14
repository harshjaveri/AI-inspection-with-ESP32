"""Section renderers for the Visual Inspection AI dashboard."""

from ui.sections.dataset_management import render_dataset_management
from ui.sections.model_training import render_model_training
from ui.sections.test_inspection import render_test_inspection
from ui.sections.live_inspection import render_live_inspection
from ui.sections.audit_analytics import render_audit_analytics

__all__ = [
    "render_dataset_management",
    "render_model_training",
    "render_test_inspection",
    "render_live_inspection",
    "render_audit_analytics",
]
