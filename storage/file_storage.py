"""
Filesystem operations for images and model artifacts.

This module abstracts away raw Path manipulations so that
core/ modules never directly call shutil, os, or glob.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from config.logging_config import get_logger

logger = get_logger(__name__)

# Image extensions we accept
DEFAULT_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FileStorage:
    """
    Manages all filesystem operations: directory creation,
    image copying, listing, and deletion.
    """

    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        logger.info("FileStorage initialized at %s", self.data_root)

    # ── Product directory structure ───────────────────────────

    def get_product_root(self, product_id: str) -> Path:
        """Return the root directory for a product's data."""
        return self.data_root / "products" / product_id

    def ensure_product_dirs(self, product_id: str) -> dict[str, Path]:
        """
        Create the standard directory structure for a product:
            products/<product_id>/good/
            products/<product_id>/bad/
            products/<product_id>/splits/

        Returns:
            Dict with keys 'root', 'good', 'bad', 'splits' → Path
        """
        root = self.get_product_root(product_id)
        dirs = {
            "root": root,
            "good": root / "good",
            "bad": root / "bad",
            "splits": root / "splits",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        logger.info("Ensured product directories for '%s'", product_id)
        return dirs

    # ── Image operations ──────────────────────────────────────

    def copy_images(
        self,
        sources: list[Path],
        destination: Path,
        extensions: set[str] | None = None,
    ) -> int:
        """
        Copy images from source paths to destination directory.
        Skips files with unsupported extensions or that don't exist.

        Returns:
            Number of successfully copied images.
        """
        extensions = extensions or DEFAULT_IMAGE_EXTENSIONS
        destination.mkdir(parents=True, exist_ok=True)
        count = 0

        for src in sources:
            src = Path(src)
            if not src.exists():
                logger.warning("Source file not found: %s", src)
                continue
            if src.suffix.lower() not in extensions:
                logger.warning("Unsupported extension '%s': %s", src.suffix, src)
                continue

            dst = destination / src.name
            # Handle filename collisions
            if dst.exists():
                stem = src.stem
                suffix = src.suffix
                counter = 1
                while dst.exists():
                    dst = destination / f"{stem}_{counter}{suffix}"
                    counter += 1

            shutil.copy2(src, dst)
            count += 1

        logger.info("Copied %d / %d images to %s", count, len(sources), destination)
        return count

    def list_images(
        self,
        directory: Path,
        extensions: set[str] | None = None,
    ) -> list[Path]:
        """
        List all image files in a directory (non-recursive).

        Returns:
            Sorted list of image file paths.
        """
        extensions = extensions or DEFAULT_IMAGE_EXTENSIONS
        directory = Path(directory)
        if not directory.exists():
            return []

        images = [
            f for f in sorted(directory.iterdir())
            if f.is_file() and f.suffix.lower() in extensions
        ]
        return images

    def count_images(
        self,
        directory: Path,
        extensions: set[str] | None = None,
    ) -> int:
        """Count image files in a directory."""
        return len(self.list_images(directory, extensions))

    def delete_images(
        self,
        directory: Path,
        filenames: list[str],
    ) -> int:
        """
        Delete specific image files from a directory.

        Returns:
            Number of successfully deleted files.
        """
        count = 0
        for fname in filenames:
            filepath = Path(directory) / fname
            if filepath.exists() and filepath.is_file():
                filepath.unlink()
                count += 1
                logger.debug("Deleted %s", filepath)
            else:
                logger.warning("File not found for deletion: %s", filepath)
        logger.info("Deleted %d / %d files from %s", count, len(filenames), directory)
        return count

    # ── Directory operations ──────────────────────────────────

    def delete_directory(self, path: Path) -> None:
        """Recursively delete a directory and all its contents."""
        path = Path(path)
        if path.exists():
            shutil.rmtree(path)
            logger.info("Deleted directory: %s", path)

    def clear_directory(self, path: Path) -> None:
        """Remove all contents of a directory but keep the directory itself."""
        path = Path(path)
        if path.exists():
            shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=True)
            logger.info("Cleared directory: %s", path)

    def directory_exists(self, path: Path) -> bool:
        """Check if a directory exists."""
        return Path(path).is_dir()

    def get_directory_size(self, path: Path) -> int:
        """Return total size in bytes of all files in a directory (recursive)."""
        path = Path(path)
        if not path.exists():
            return 0
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
