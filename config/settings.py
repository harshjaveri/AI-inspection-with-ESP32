"""
Global application settings for the AI Visual Inspection Platform.

All configurable paths, thresholds, and defaults live here.
Modules receive an AppSettings instance via dependency injection —
they never read environment variables or config files directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AppSettings:
    """Global application configuration."""

    # ── Paths ─────────────────────────────────────────────────
    data_root: Path = field(default_factory=lambda: Path("data"))
    models_root: Path = field(default_factory=lambda: Path("data/models"))
    logs_root: Path = field(default_factory=lambda: Path("logs"))
    db_path: Path = field(default_factory=lambda: Path("data/metadata.db"))

    # ── Dataset validation defaults ───────────────────────────
    min_images_per_class: int = 20
    max_class_imbalance_ratio: float = 3.0
    min_image_resolution: tuple[int, int] = (64, 64)
    supported_extensions: frozenset[str] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    # ── Training defaults ─────────────────────────────────────
    default_epochs: int = 20
    default_batch_size: int = 32
    default_learning_rate: float = 1e-3
    default_image_size: int = 224
    default_backbone: str = "resnet18"

    # ── Decision thresholds ───────────────────────────────────
    pass_threshold: float = 0.85
    reject_threshold: float = 0.85

    # ── Device ────────────────────────────────────────────────
    device: str = "auto"   # "auto" | "cuda" | "mps" | "cpu"

    def ensure_directories(self) -> None:
        """Create all required runtime directories if they don't exist."""
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.logs_root.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
