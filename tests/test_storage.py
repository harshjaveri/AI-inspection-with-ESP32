"""
Unit tests for storage layer (FileStorage and MetadataStore).
"""

import tempfile
import unittest
from pathlib import Path

from storage.file_storage import FileStorage
from storage.metadata_store import MetadataStore


class TestFileStorage(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage = FileStorage(Path(self.temp_dir.name))

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_ensure_product_dirs(self):
        dirs = self.storage.ensure_product_dirs("test-prod")
        self.assertTrue(dirs["good"].exists())
        self.assertTrue(dirs["bad"].exists())
        self.assertTrue(dirs["splits"].exists())

    def test_list_and_count_images(self):
        dirs = self.storage.ensure_product_dirs("prod1")
        sample_img = dirs["good"] / "img1.png"
        sample_img.write_bytes(b"fake image data")

        images = self.storage.list_images(dirs["good"])
        self.assertEqual(len(images), 1)
        count = self.storage.count_images(dirs["good"])
        self.assertEqual(count, 1)


class TestMetadataStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "metadata.db"
        self.store = MetadataStore(db_path)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_save_and_load_product(self):
        data = {
            "product_id": "p1",
            "name": "Test Washer",
            "description": "A test washer",
            "created_at": "2026-10-04T00:00:00",
            "updated_at": "2026-10-04T00:00:00"
        }
        self.store.save_product(data)

        loaded = self.store.get_product("p1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["name"], "Test Washer")

    def test_list_products(self):
        self.store.save_product({"product_id": "p1", "name": "P1", "created_at": "2026-10-04", "updated_at": "2026-10-04"})
        self.store.save_product({"product_id": "p2", "name": "P2", "created_at": "2026-10-04", "updated_at": "2026-10-04"})

        products = self.store.list_products()
        self.assertEqual(len(products), 2)


if __name__ == "__main__":
    unittest.main()
