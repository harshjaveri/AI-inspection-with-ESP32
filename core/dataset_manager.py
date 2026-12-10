"""
Dataset Manager — Image ingestion, organization, and train/val/test splitting.

Handles the lifecycle of a product's image dataset:
1. Add GOOD / BAD images
2. List & count images
3. Create train/val/test splits
4. Clear or remove images
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from config.logging_config import get_logger
from models.data_models import DatasetInfo
from models.enums import DatasetStatus
from storage.file_storage import FileStorage

logger = get_logger(__name__)


class DatasetManager:
    """
    Manages GOOD/BAD image collections for a product.
    Handles upload, organization, and train/val/test splitting.
    """

    def __init__(self, data_root: Path, file_storage: FileStorage) -> None:
        self.data_root = Path(data_root)
        self.file_storage = file_storage

    # ── Image operations ──────────────────────────────────────

    def add_images(
        self,
        product_id: str,
        label: str,
        image_paths: list[Path],
    ) -> int:
        """
        Copy images into the product's good/ or bad/ directory.

        Args:
            product_id: The product slug.
            label: 'good' or 'bad'.
            image_paths: Source image file paths.

        Returns:
            Count of successfully added images.

        Raises:
            ValueError: If label is not 'good' or 'bad'.
        """
        label = label.lower().strip()
        if label not in ("good", "bad"):
            raise ValueError(f"Label must be 'good' or 'bad', got '{label}'")

        dirs = self.file_storage.ensure_product_dirs(product_id)
        destination = dirs[label]
        count = self.file_storage.copy_images(image_paths, destination)
        logger.info(
            "Added %d %s images to product '%s'", count, label.upper(), product_id
        )
        return count

    def add_image(
        self,
        product_id: str,
        label: str,
        image,
        filename: str = "sample.png",
    ) -> Path:
        """Add a single PIL Image or image file path to product's label directory."""
        label = label.lower().strip()
        if label not in ("good", "bad"):
            raise ValueError(f"Label must be 'good' or 'bad', got '{label}'")

        dirs = self.file_storage.ensure_product_dirs(product_id)
        target_dir = dirs[label]
        target_path = target_dir / filename

        if hasattr(image, "save"):
            image.save(target_path)
        elif isinstance(image, (str, Path)):
            shutil.copy(image, target_path)
        return target_path

    def remove_images(
        self,
        product_id: str,
        label: str,
        filenames: list[str],
    ) -> int:
        """
        Remove specific images from a product's dataset.

        Returns:
            Count of successfully removed images.
        """
        label = label.lower().strip()
        if label not in ("good", "bad"):
            raise ValueError(f"Label must be 'good' or 'bad', got '{label}'")

        directory = self._get_label_dir(product_id, label)
        return self.file_storage.delete_images(directory, filenames)

    def list_images(self, product_id: str, label: str) -> list[Path]:
        """List all image paths for a given label."""
        label = label.lower().strip()
        if label not in ("good", "bad"):
            raise ValueError(f"Label must be 'good' or 'bad', got '{label}'")

        directory = self._get_label_dir(product_id, label)
        return self.file_storage.list_images(directory)

    # ── Dataset info ──────────────────────────────────────────

    def get_dataset_info(self, product_id: str) -> DatasetInfo:
        """Return current dataset statistics for a product."""
        dirs = self.file_storage.ensure_product_dirs(product_id)

        good_count = self.file_storage.count_images(dirs["good"])
        bad_count = self.file_storage.count_images(dirs["bad"])
        total = good_count + bad_count

        # Determine status
        split_dir = dirs["splits"]
        has_splits = (
            (split_dir / "train" / "good").exists()
            and (split_dir / "train" / "bad").exists()
        )

        if has_splits:
            status = DatasetStatus.SPLIT
        elif total > 0:
            status = DatasetStatus.COLLECTING
        else:
            status = DatasetStatus.COLLECTING

        return DatasetInfo(
            product_id=product_id,
            good_count=good_count,
            bad_count=bad_count,
            total_count=total,
            status=status,
            good_dir=dirs["good"],
            bad_dir=dirs["bad"],
            split_dir=dirs["splits"] if has_splits else None,
        )

    def get_dataset_summary(self, product_id: str) -> DatasetInfo:
        """Alias for get_dataset_info."""
        return self.get_dataset_info(product_id)

    # ── Train/Val/Test splitting ──────────────────────────────

    def create_splits(
        self,
        product_id: str,
        train: float = 0.8,
        val: float = 0.0,
        test: float = 0.2,
        seed: int = 42,
    ) -> Path:
        """
        Split dataset into train/val/test directories.

        Creates the following structure:
            splits/train/good/  splits/train/bad/
            splits/val/good/    splits/val/bad/
            splits/test/good/   splits/test/bad/

        Images are COPIED (not moved) so the original good/ and bad/
        directories remain intact.

        Args:
            product_id: The product slug.
            train: Training split fraction (default 0.7).
            val: Validation split fraction (default 0.15).
            test: Test split fraction (default 0.15).
            seed: Random seed for reproducibility.

        Returns:
            Path to the splits root directory.

        Raises:
            ValueError: If splits don't sum to 1.0 or dataset is empty.
        """
        # Validate split ratios
        total_ratio = train + val + test
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.3f} "
                f"(train={train}, val={val}, test={test})"
            )

        # Get images
        good_images = self.list_images(product_id, "good")
        bad_images = self.list_images(product_id, "bad")

        if not good_images or not bad_images:
            raise ValueError(
                f"Dataset for '{product_id}' is incomplete: "
                f"good={len(good_images)}, bad={len(bad_images)}. "
                f"Both classes need at least 1 image."
            )

        # Prepare splits directory
        dirs = self.file_storage.ensure_product_dirs(product_id)
        splits_root = dirs["splits"]
        # Clear any previous splits
        self.file_storage.clear_directory(splits_root)

        # Create subdirectories
        for split_name in ("train", "val", "test"):
            for label in ("good", "bad"):
                (splits_root / split_name / label).mkdir(parents=True, exist_ok=True)

        # Shuffle and split each class independently
        rng = random.Random(seed)
        for label, images in [("good", good_images), ("bad", bad_images)]:
            shuffled = images.copy()
            rng.shuffle(shuffled)

            n = len(shuffled)
            n_train = int(n * train)
            n_val = int(n * val)
            # test gets the remainder to ensure we don't lose images to rounding
            n_test = n - n_train - n_val

            splits = {
                "train": shuffled[:n_train],
                "val": shuffled[n_train:n_train + n_val],
                "test": shuffled[n_train + n_val:],
            }

            for split_name, split_images in splits.items():
                dest = splits_root / split_name / label
                self.file_storage.copy_images(split_images, dest)

            logger.info(
                "Split %s/%s: train=%d, val=%d, test=%d",
                product_id, label.upper(), n_train, n_val, n_test,
            )

        logger.info("Created dataset splits at %s", splits_root)
        return splits_root

    # ── Cleanup ───────────────────────────────────────────────

    def clear_dataset(self, product_id: str) -> None:
        """Remove all images and splits for a product."""
        dirs = self.file_storage.ensure_product_dirs(product_id)
        self.file_storage.clear_directory(dirs["good"])
        self.file_storage.clear_directory(dirs["bad"])
        self.file_storage.clear_directory(dirs["splits"])
        logger.info("Cleared entire dataset for product '%s'", product_id)

    def clear_splits(self, product_id: str) -> None:
        """Remove only the splits, keeping original images."""
        dirs = self.file_storage.ensure_product_dirs(product_id)
        self.file_storage.clear_directory(dirs["splits"])
        logger.info("Cleared splits for product '%s'", product_id)

    # ── Helpers ───────────────────────────────────────────────

    def _get_label_dir(self, product_id: str, label: str) -> Path:
        """Get the directory path for a specific label."""
        return self.file_storage.get_product_root(product_id) / label
