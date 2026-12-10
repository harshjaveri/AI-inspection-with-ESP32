"""
ML utilities.
"""

from __future__ import annotations

import torch

from config.logging_config import get_logger

logger = get_logger(__name__)


def select_device(preference: str = "auto") -> str:
    """
    Select the best available compute device.

    Args:
        preference: "auto", "cuda", "mps", or "cpu".

    Returns:
        Device string suitable for torch.device().
    """
    if preference == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = preference

    logger.info("Selected device: %s", device)
    return device
