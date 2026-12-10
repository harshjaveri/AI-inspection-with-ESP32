"""
Dataset Validator — Pre-training quality checks.

Before spending GPU time on training, this module verifies that the
dataset is usable: enough images, balanced classes, no corrupt files,
no excessive duplicates, and adequate resolution.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from config.logging_config import get_logger
from models.data_models import DatasetInfo, DatasetValidationReport

logger = get_logger(__name__)


class DatasetValidator:
    """
    Validates dataset quality before training.
    Produces a DatasetValidationReport with pass/fail status,
    warnings, and errors.
    """

    def __init__(
        self,
        min_images_per_class: int = 20,
        max_balance_ratio: float = 3.0,
        min_resolution: tuple[int, int] = (64, 64),
    ) -> None:
        """
        Args:
            min_images_per_class: Minimum images required per class (good/bad).
            max_balance_ratio: Maximum allowed ratio of
                               max_class / min_class before warning.
            min_resolution: Minimum (width, height) before warning.
        """
        self.min_images_per_class = min_images_per_class
        self.max_balance_ratio = max_balance_ratio
        self.min_resolution = min_resolution

    def validate_dataset(self, dataset_info: DatasetInfo) -> DatasetValidationReport:
        """Alias for validate."""
        return self.validate(dataset_info)

    def validate(self, dataset_info: DatasetInfo) -> DatasetValidationReport:
        """
        Run all validation checks and return a comprehensive report.

        Checks performed:
        1. Minimum sample count per class
        2. Class balance ratio
        3. Image file integrity (readable by PIL)
        4. Duplicate detection (via file hash)
        5. Resolution checks
        """
        errors: list[str] = []
        warnings: list[str] = []
        resolution_warnings: list[str] = []

        good_count = dataset_info.good_count
        bad_count = dataset_info.bad_count
        total = good_count + bad_count

        # 1. Minimum samples
        min_ok, min_msgs = self.check_minimum_samples(good_count, bad_count)
        if not min_ok:
            errors.extend(min_msgs)
        elif min_msgs:
            warnings.extend(min_msgs)

        # 2. Class balance
        balance_ok, balance_msgs = self.check_class_balance(good_count, bad_count)
        if not balance_ok:
            warnings.extend(balance_msgs)

        # Calculate balance ratio
        if good_count > 0 and bad_count > 0:
            balance_ratio = min(good_count, bad_count) / max(good_count, bad_count)
        elif total == 0:
            balance_ratio = 0.0
        else:
            balance_ratio = 0.0

        # 3. Image integrity
        all_images: list[Path] = []
        if dataset_info.good_dir and dataset_info.good_dir.exists():
            all_images.extend(self._list_images(dataset_info.good_dir))
        if dataset_info.bad_dir and dataset_info.bad_dir.exists():
            all_images.extend(self._list_images(dataset_info.bad_dir))

        invalid_files = self.check_image_integrity(all_images)
        invalid_count = len(invalid_files)
        if invalid_count > 0:
            warnings.append(
                f"{invalid_count} image(s) could not be read and will be skipped: "
                + ", ".join(f.name for f in invalid_files[:5])
                + ("..." if invalid_count > 5 else "")
            )

        # 4. Duplicates
        duplicates = self.find_duplicates(all_images)
        duplicate_count = len(duplicates)
        if duplicate_count > 0:
            warnings.append(
                f"{duplicate_count} potential duplicate pair(s) detected."
            )

        # 5. Resolution
        res_warnings = self.check_resolution(all_images)
        resolution_warnings.extend(res_warnings)
        if res_warnings:
            warnings.append(
                f"{len(res_warnings)} image(s) below minimum resolution "
                f"({self.min_resolution[0]}x{self.min_resolution[1]})."
            )

        # Determine overall validity
        is_valid = len(errors) == 0

        report = DatasetValidationReport(
            is_valid=is_valid,
            good_count=good_count,
            bad_count=bad_count,
            total_count=total,
            class_balance_ratio=balance_ratio,
            duplicate_count=duplicate_count,
            invalid_file_count=invalid_count,
            resolution_warnings=resolution_warnings,
            warnings=warnings,
            errors=errors,
        )

        logger.info(
            "Dataset validation for '%s': valid=%s, good=%d, bad=%d, "
            "warnings=%d, errors=%d",
            dataset_info.product_id, is_valid, good_count, bad_count,
            len(warnings), len(errors),
        )
        return report

    # ── Individual checks ─────────────────────────────────────

    def check_minimum_samples(
        self, good_count: int, bad_count: int
    ) -> tuple[bool, list[str]]:
        """
        Check if each class has at least min_images_per_class images.

        Returns:
            (passed, messages)
        """
        messages = []
        passed = True

        if good_count < self.min_images_per_class:
            passed = False
            messages.append(
                f"GOOD class has {good_count} images, "
                f"minimum required is {self.min_images_per_class}."
            )
        if bad_count < self.min_images_per_class:
            passed = False
            messages.append(
                f"BAD class has {bad_count} images, "
                f"minimum required is {self.min_images_per_class}."
            )

        return passed, messages

    def check_class_balance(
        self, good_count: int, bad_count: int
    ) -> tuple[bool, list[str]]:
        """
        Check if classes are reasonably balanced.

        Returns:
            (acceptable, messages)
        """
        messages = []
        if good_count == 0 or bad_count == 0:
            return False, ["One or both classes have zero images."]

        ratio = max(good_count, bad_count) / min(good_count, bad_count)
        if ratio > self.max_balance_ratio:
            majority = "GOOD" if good_count > bad_count else "BAD"
            minority = "BAD" if majority == "GOOD" else "GOOD"
            messages.append(
                f"Class imbalance detected ({ratio:.1f}:1). "
                f"{majority} has significantly more images than {minority}. "
                f"Consider adding more {minority} examples."
            )
            return False, messages

        return True, messages

    def find_duplicates(self, image_paths: list[Path]) -> list[tuple[Path, Path]]:
        """
        Find duplicate images using MD5 file hashing.

        Returns:
            List of (original, duplicate) path pairs.
        """
        hash_map: dict[str, Path] = {}
        duplicates: list[tuple[Path, Path]] = []

        for path in image_paths:
            try:
                file_hash = self._file_hash(path)
                if file_hash in hash_map:
                    duplicates.append((hash_map[file_hash], path))
                else:
                    hash_map[file_hash] = path
            except Exception as e:
                logger.warning("Could not hash file %s: %s", path, e)

        return duplicates

    def check_image_integrity(self, image_paths: list[Path]) -> list[Path]:
        """
        Check if image files can be opened and read by PIL.

        Returns:
            List of unreadable/corrupt image files.
        """
        invalid: list[Path] = []
        for path in image_paths:
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception:
                invalid.append(path)
                logger.debug("Invalid image file: %s", path)
        return invalid

    def check_resolution(self, image_paths: list[Path]) -> list[str]:
        """
        Check if images meet minimum resolution requirements.

        Returns:
            List of warning messages for low-resolution images.
        """
        warnings: list[str] = []
        min_w, min_h = self.min_resolution

        for path in image_paths:
            try:
                with Image.open(path) as img:
                    w, h = img.size
                    if w < min_w or h < min_h:
                        warnings.append(
                            f"{path.name}: {w}x{h} "
                            f"(minimum {min_w}x{min_h})"
                        )
            except Exception:
                pass  # integrity check handles this
        return warnings

    # ── Helpers ───────────────────────────────────────────────

    @staticmethod
    def _file_hash(path: Path, chunk_size: int = 8192) -> str:
        """Compute MD5 hash of a file."""
        h = hashlib.md5()
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _list_images(directory: Path) -> list[Path]:
        """List image files in a directory."""
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if not directory.exists():
            return []
        return [
            f for f in sorted(directory.iterdir())
            if f.is_file() and f.suffix.lower() in extensions
        ]
