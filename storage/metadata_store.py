"""
SQLite-backed metadata persistence for products, models, and inspections.

This is the single source of truth for all structured metadata.
Image files and model weights live on the filesystem (via FileStorage);
everything else lives here.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from models.enums import ModelStatus, InspectionResult

logger = get_logger(__name__)


class MetadataStore:
    """
    Lightweight SQLite store for product, model, and inspection metadata.

    Thread-safety: each method opens/closes its own connection to support
    Streamlit's multi-threaded model. For heavy concurrent loads, consider
    connection pooling — but that's overkill for this project scope.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info("MetadataStore initialized at %s", self.db_path)

    # ── Schema ────────────────────────────────────────────────

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS products (
                    product_id   TEXT PRIMARY KEY,
                    name         TEXT NOT NULL,
                    description  TEXT DEFAULT '',
                    created_at   TEXT NOT NULL,
                    updated_at   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS models (
                    model_id         TEXT PRIMARY KEY,
                    product_id       TEXT NOT NULL,
                    version          INTEGER NOT NULL,
                    status           TEXT NOT NULL,
                    model_path       TEXT,
                    created_at       TEXT NOT NULL,
                    training_config  TEXT,   -- JSON
                    metrics          TEXT,   -- JSON
                    dataset_snapshot TEXT,   -- JSON
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                );

                CREATE TABLE IF NOT EXISTS inspections (
                    inspection_id  TEXT PRIMARY KEY,
                    product_id     TEXT NOT NULL,
                    model_id       TEXT NOT NULL,
                    image_path     TEXT,
                    prediction     TEXT,     -- JSON
                    decision       TEXT NOT NULL,
                    timestamp      TEXT NOT NULL,
                    review_notes   TEXT DEFAULT '',
                    FOREIGN KEY (product_id) REFERENCES products(product_id),
                    FOREIGN KEY (model_id) REFERENCES models(model_id)
                );

                CREATE INDEX IF NOT EXISTS idx_models_product
                    ON models(product_id);

                CREATE INDEX IF NOT EXISTS idx_inspections_product
                    ON inspections(product_id);

                CREATE INDEX IF NOT EXISTS idx_inspections_timestamp
                    ON inspections(timestamp);
            """)
        logger.debug("Database schema initialized")

    def _connect(self) -> sqlite3.Connection:
        """Open a new connection with row-factory support."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    # ── Products ──────────────────────────────────────────────

    def save_product(
        self,
        product_id: str | dict,
        name: str | None = None,
        description: str = "",
        created_at: datetime | str | None = None,
        updated_at: datetime | str | None = None
    ) -> None:
        """Insert or replace a product record."""
        if isinstance(product_id, dict):
            data = product_id
            product_id = data.get("product_id") or data.get("id")
            name = data.get("name")
            description = data.get("description", "")
            created_at = data.get("created_at")
            updated_at = data.get("updated_at")

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at)
            except Exception:
                created_at = now
        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at)
            except Exception:
                updated_at = now

        created_at = created_at or now
        updated_at = updated_at or now

        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO products
                    (product_id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (product_id, name, description,
                  created_at.isoformat(), updated_at.isoformat()))
        logger.debug("Saved product '%s'", product_id)

    def load_product(self, product_id: str) -> Optional[dict]:
        """Load a single product. Returns dict or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE product_id = ?", (product_id,)
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def get_product(self, product_id: str) -> Optional[dict]:
        """Alias for load_product."""
        return self.load_product(product_id)

    def list_products(self) -> list[dict]:
        """Return all products ordered by creation date."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM products ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_product(self, product_id: str) -> None:
        """Delete a product and all its models and inspections (cascade)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM inspections WHERE product_id = ?", (product_id,))
            conn.execute("DELETE FROM models WHERE product_id = ?", (product_id,))
            conn.execute("DELETE FROM products WHERE product_id = ?", (product_id,))
        logger.info("Deleted product '%s' and all associated data", product_id)

    # ── Models ────────────────────────────────────────────────

    def save_model_info(
        self,
        model_id: str,
        product_id: str,
        version: int,
        status: str,
        model_path: str | None = None,
        created_at: datetime | None = None,
        training_config: dict | None = None,
        metrics: dict | None = None,
        dataset_snapshot: dict | None = None,
    ) -> None:
        """Insert or replace a model record."""
        created_at = created_at or datetime.now(timezone.utc).replace(tzinfo=None)
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO models
                    (model_id, product_id, version, status, model_path,
                     created_at, training_config, metrics, dataset_snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model_id, product_id, version, status, model_path,
                created_at.isoformat(),
                json.dumps(training_config, default=str) if training_config else None,
                json.dumps(metrics, default=str) if metrics else None,
                json.dumps(dataset_snapshot, default=str) if dataset_snapshot else None,
            ))
        logger.debug("Saved model '%s'", model_id)

    def load_model_info(self, model_id: str) -> Optional[dict]:
        """Load a single model record. Returns dict or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE model_id = ?", (model_id,)
            ).fetchone()
        if row is None:
            return None
        return self._parse_model_row(row)

    def list_model_infos(self, product_id: str | None = None) -> list[dict]:
        """List models, optionally filtered by product."""
        with self._connect() as conn:
            if product_id:
                rows = conn.execute(
                    "SELECT * FROM models WHERE product_id = ? ORDER BY version DESC",
                    (product_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM models ORDER BY created_at DESC"
                ).fetchall()
        return [self._parse_model_row(r) for r in rows]

    def get_latest_model(self, product_id: str) -> Optional[dict]:
        """Get the highest-version READY model for a product."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT * FROM models
                WHERE product_id = ? AND status = ?
                ORDER BY version DESC LIMIT 1
            """, (product_id, ModelStatus.READY.value)).fetchone()
        if row is None:
            return None
        return self._parse_model_row(row)

    def delete_model_info(self, model_id: str) -> None:
        """Delete a model record."""
        with self._connect() as conn:
            conn.execute("DELETE FROM inspections WHERE model_id = ?", (model_id,))
            conn.execute("DELETE FROM models WHERE model_id = ?", (model_id,))
        logger.info("Deleted model '%s'", model_id)

    def update_model_status(self, model_id: str, status: str) -> None:
        """Update just the status field of a model."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE models SET status = ? WHERE model_id = ?",
                (status, model_id)
            )
        logger.debug("Updated model '%s' status to '%s'", model_id, status)

    def update_model_threshold(self, model_id: str, threshold: float) -> None:
        """Update the decision threshold for a model inside its training_config."""
        with self._connect() as conn:
            row = conn.execute("SELECT training_config FROM models WHERE model_id = ?", (model_id,)).fetchone()
            if row:
                config = json.loads(row["training_config"]) if row["training_config"] else {}
                config["threshold"] = float(threshold)
                conn.execute(
                    "UPDATE models SET training_config = ? WHERE model_id = ?",
                    (json.dumps(config), model_id)
                )
        logger.info("Updated model '%s' threshold to %.2f", model_id, threshold)

    def _parse_model_row(self, row: sqlite3.Row) -> dict:
        """Parse JSON fields in a model row."""
        d = dict(row)
        for json_field in ("training_config", "metrics", "dataset_snapshot"):
            if d.get(json_field):
                d[json_field] = json.loads(d[json_field])
        return d

    # ── Inspections ───────────────────────────────────────────

    def save_inspection(
        self,
        inspection_id: str,
        product_id: str,
        model_id: str,
        decision: str,
        timestamp: datetime | None = None,
        image_path: str | None = None,
        prediction: dict | None = None,
        review_notes: str = "",
    ) -> None:
        """Insert an inspection record."""
        timestamp = timestamp or datetime.now(timezone.utc).replace(tzinfo=None)
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO inspections
                    (inspection_id, product_id, model_id, image_path,
                     prediction, decision, timestamp, review_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                inspection_id, product_id, model_id, image_path,
                json.dumps(prediction) if prediction else None,
                decision, timestamp.isoformat(), review_notes,
            ))

    def query_inspections(
        self,
        product_id: str | None = None,
        limit: int = 100,
        since: datetime | None = None,
    ) -> list[dict]:
        """Query inspection history with optional filters."""
        query = "SELECT * FROM inspections WHERE 1=1"
        params: list = []

        if product_id:
            query += " AND product_id = ?"
            params.append(product_id)
        if since:
            query += " AND timestamp >= ?"
            params.append(since.isoformat())

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            if d.get("prediction"):
                d["prediction"] = json.loads(d["prediction"])
            results.append(d)
        return results

    def get_inspection_summary(self, product_id: str) -> dict:
        """
        Return aggregate inspection stats for a product.

        Returns:
            {
                "total": int,
                "pass": int,
                "reject": int,
                "review": int,
                "pass_rate": float
            }
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT decision, COUNT(*) as cnt
                FROM inspections
                WHERE product_id = ?
                GROUP BY decision
            """, (product_id,)).fetchall()

        counts = {
            "total": 0,
            "pass": 0,
            "reject": 0,
            "review": 0,
        }
        for row in rows:
            decision = row["decision"]
            cnt = row["cnt"]
            counts["total"] += cnt
            if decision == InspectionResult.PASS.value:
                counts["pass"] = cnt
            elif decision == InspectionResult.REJECT.value:
                counts["reject"] = cnt
            elif decision == InspectionResult.REVIEW.value:
                counts["review"] = cnt

        counts["pass_rate"] = (
            counts["pass"] / counts["total"] if counts["total"] > 0 else 0.0
        )
        return counts
