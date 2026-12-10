"""
Centralized logging configuration for the platform.
"""

import logging
import sys
from pathlib import Path


class SafeFileHandler(logging.FileHandler):
    """FileHandler that safely handles missing directories or handles emit failures."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            parent = Path(self.baseFilename).parent
            if not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)
            super().emit(record)
        except (FileNotFoundError, OSError):
            # Target directory or file was removed (e.g. test directory teardown)
            pass
        except Exception:
            self.handleError(record)


def reset_logging() -> None:
    """Clear all handlers and close files attached to the inspection_platform logger."""
    root_logger = logging.getLogger("inspection_platform")
    for handler in list(root_logger.handlers):
        try:
            handler.close()
        except Exception:
            pass
    root_logger.handlers.clear()


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> None:
    """
    Configure application-wide logging.

    Args:
        log_dir: Directory for log files. If None, logs only to console.
        level: Logging level (default INFO).
    """
    root_logger = logging.getLogger("inspection_platform")
    root_logger.setLevel(level)

    # Clear existing handlers to avoid duplicates and release file locks on Windows
    for handler in list(root_logger.handlers):
        try:
            handler.close()
        except Exception:
            pass
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    root_logger.addHandler(console_handler)

    # File handler (if log directory provided)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = SafeFileHandler(
            log_dir / "platform.log", encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
        )
        file_handler.setFormatter(file_fmt)
        root_logger.addHandler(file_handler)

    root_logger.info("Logging initialized (level=%s)", logging.getLevelName(level))


def get_logger(name: str) -> logging.Logger:
    """
    Get a child logger under the platform namespace.

    Usage:
        from config.logging_config import get_logger
        logger = get_logger(__name__)
        logger.info("Hello from %s", __name__)
    """
    return logging.getLogger(f"inspection_platform.{name}")
