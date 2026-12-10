"""
Product Manager — CRUD operations for inspection products.

Each "product" is a named inspection project (e.g. "Metal Washer").
Creating a product sets up its filesystem directories and database record.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from models.data_models import Product, ModelInfo
from storage.file_storage import FileStorage
from storage.metadata_store import MetadataStore

logger = get_logger(__name__)


class ProductManager:
    """
    Creates, lists, updates, and deletes inspection products.
    Each product gets its own dataset directory and model namespace.
    """

    def __init__(
        self,
        data_root: Path,
        metadata_store: MetadataStore,
        file_storage: FileStorage,
    ) -> None:
        self.data_root = Path(data_root)
        self.metadata_store = metadata_store
        self.file_storage = file_storage

    # ── Public API ────────────────────────────────────────────

    def create_product(self, name: str, description: str = "") -> Product:
        """
        Create a new product and its directory structure.

        Args:
            name: Human-readable product name (e.g. "Metal Washer").
            description: Optional description.

        Returns:
            The created Product.

        Raises:
            ValueError: If a product with this name already exists.
        """
        product_id = self._slugify(name)

        # Check for duplicates
        existing = self.metadata_store.load_product(product_id)
        if existing is not None:
            raise ValueError(
                f"Product '{name}' (id='{product_id}') already exists. "
                f"Choose a different name."
            )

        # Create filesystem directories
        self.file_storage.ensure_product_dirs(product_id)

        # Create database record
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self.metadata_store.save_product(
            product_id=product_id,
            name=name,
            description=description,
            created_at=now,
            updated_at=now,
        )

        product = Product(
            product_id=product_id,
            name=name,
            description=description,
            created_at=now,
            updated_at=now,
        )
        logger.info("Created product '%s' (id='%s')", name, product_id)
        return product

    def get_product(self, product_id: str) -> Product:
        """
        Retrieve a product by its slug ID.

        Raises:
            KeyError: If the product doesn't exist.
        """
        data = self.metadata_store.load_product(product_id)
        if data is None:
            raise KeyError(f"Product '{product_id}' not found")
        return Product.from_dict(data)

    def list_products(self) -> list[Product]:
        """Return all registered products, newest first."""
        rows = self.metadata_store.list_products()
        return [Product.from_dict(r) for r in rows]

    def update_product(
        self,
        product_id: str,
        name: str | None = None,
        description: str | None = None,
    ) -> Product:
        """
        Update product metadata (name, description).

        Returns:
            The updated Product.

        Raises:
            KeyError: If the product doesn't exist.
        """
        product = self.get_product(product_id)

        if name is not None:
            product.name = name
        if description is not None:
            product.description = description
        product.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)

        self.metadata_store.save_product(
            product_id=product.product_id,
            name=product.name,
            description=product.description,
            created_at=product.created_at,
            updated_at=product.updated_at,
        )
        logger.info("Updated product '%s'", product_id)
        return product

    def delete_product(self, product_id: str, delete_data: bool = False) -> None:
        """
        Remove a product. Optionally delete its images and models.

        Args:
            product_id: The product slug.
            delete_data: If True, also delete images and model files from disk.
        """
        # Verify it exists
        self.get_product(product_id)

        # Delete from database (cascades to models and inspections)
        self.metadata_store.delete_product(product_id)

        # Optionally delete filesystem data
        if delete_data:
            product_root = self.file_storage.get_product_root(product_id)
            self.file_storage.delete_directory(product_root)

            models_root = self.data_root / "models" / product_id
            self.file_storage.delete_directory(models_root)

        logger.info(
            "Deleted product '%s' (delete_data=%s)", product_id, delete_data
        )

    def product_exists(self, product_id: str) -> bool:
        """Check if a product exists."""
        return self.metadata_store.load_product(product_id) is not None

    def get_latest_model(self, product_id: str) -> Optional[ModelInfo]:
        """Get the most recent READY model for a product."""
        data = self.metadata_store.get_latest_model(product_id)
        if data is None:
            return None
        return ModelInfo.from_dict(data)

    def update_model_threshold(self, product_id: str, model_version: str, threshold: float) -> None:
        """Update decision threshold for a model."""
        self.metadata_store.update_model_threshold(model_version, threshold)

    # ── Helpers ───────────────────────────────────────────────

    @staticmethod
    def _slugify(name: str) -> str:
        """
        Convert a product name to a filesystem-safe slug.

        'Metal Washer' → 'metal-washer'
        'PCB Board (v2)' → 'pcb-board-v2'
        """
        slug = name.lower().strip()
        slug = re.sub(r"[^\w\s-]", "", slug)   # remove special chars
        slug = re.sub(r"[\s_]+", "-", slug)     # spaces/underscores → hyphens
        slug = re.sub(r"-+", "-", slug)         # collapse multiple hyphens
        slug = slug.strip("-")
        if not slug:
            raise ValueError(f"Cannot create slug from name: '{name}'")
        return slug
