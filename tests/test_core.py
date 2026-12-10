"""
Unit tests for core business logic (ProductManager, DatasetManager, DatasetValidator).
"""

import tempfile
import unittest
from pathlib import Path
from PIL import Image

from storage.file_storage import FileStorage
from storage.metadata_store import MetadataStore
from core.product_manager import ProductManager
from core.dataset_manager import DatasetManager
from core.dataset_validator import DatasetValidator
from models.enums import DatasetStatus


class TestCoreServices(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        data_root = Path(self.temp_dir.name)
        db_path = data_root / "metadata.db"

        self.file_storage = FileStorage(data_root)
        self.metadata_store = MetadataStore(db_path)

        self.product_mgr = ProductManager(data_root, self.metadata_store, self.file_storage)
        self.dataset_mgr = DatasetManager(data_root, self.file_storage)
        self.validator = DatasetValidator(min_images_per_class=5, max_balance_ratio=3.0)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_create_and_get_product(self):
        prod = self.product_mgr.create_product("Widget X", "High-precision widget")
        self.assertEqual(prod.name, "Widget X")

        fetched = self.product_mgr.get_product(prod.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.id, prod.id)

    def test_dataset_summary_and_validation(self):
        prod = self.product_mgr.create_product("Gear Y")
        img = Image.new('RGB', (100, 100), 'white')

        # Add 6 GOOD and 6 BAD images
        for i in range(6):
            self.dataset_mgr.add_image(prod.id, "GOOD", img, f"g_{i}.png")
            self.dataset_mgr.add_image(prod.id, "BAD", img, f"b_{i}.png")

        summary = self.dataset_mgr.get_dataset_summary(prod.id)
        self.assertEqual(summary.good_count, 6)
        self.assertEqual(summary.bad_count, 6)
        self.assertEqual(summary.total_images, 12)

        val_res = self.validator.validate(summary)
        self.assertTrue(val_res.is_valid)


if __name__ == "__main__":
    unittest.main()
