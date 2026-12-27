"""
Inspection Logger — Structured audit trail for all inspection events.

Every inspection (whether automated or manually reviewed) gets logged here.
This data feeds the dashboard analytics and provides an audit trail.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from config.logging_config import get_logger
from models.data_models import InspectionRecord, PredictionResult
from models.enums import InspectionResult as InspectionResultEnum
from storage.metadata_store import MetadataStore

logger = get_logger(__name__)


class InspectionLogger:
    """
    Records every inspection event for audit trail, analytics,
    and dashboard display.
    """

    def __init__(self, metadata_store: MetadataStore) -> None:
        self.metadata_store = metadata_store

    def log_inspection(self, record: InspectionRecord) -> None:
        """
        Persist an inspection event to the database.

        If the record has no inspection_id, one will be generated.
        """
        if not record.inspection_id:
            record.inspection_id = str(uuid.uuid4())

        prediction_dict = None
        if record.prediction is not None:
            prediction_dict = {
                "label": record.prediction.label,
                "confidence": record.prediction.confidence,
                "probabilities": record.prediction.probabilities,
            }
            if record.prediction.detections is not None:
                prediction_dict["detections"] = [asdict(d) for d in record.prediction.detections]

        self.metadata_store.save_inspection(
            inspection_id=record.inspection_id,
            product_id=record.product_id,
            model_id=record.model_id,
            decision=record.decision.value,
            timestamp=record.timestamp,
            image_path=str(record.image_path) if record.image_path else None,
            prediction=prediction_dict,
            review_notes=record.review_notes,
        )
        logger.debug(
            "Logged inspection %s: %s (product=%s, model=%s)",
            record.inspection_id, record.decision.value,
            record.product_id, record.model_id,
        )

    def create_and_log(
        self,
        product_id: str,
        model_id: str,
        prediction: PredictionResult,
        decision: InspectionResultEnum,
        image_path: Path | None = None,
        review_notes: str = "",
    ) -> InspectionRecord:
        """
        Convenience method: create an InspectionRecord and log it in one call.

        Returns:
            The created InspectionRecord.
        """
        record = InspectionRecord(
            inspection_id=str(uuid.uuid4()),
            product_id=product_id,
            model_id=model_id,
            image_path=image_path,
            prediction=prediction,
            decision=decision,
            timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
            review_notes=review_notes,
        )
        self.log_inspection(record)
        return record

    def get_inspections(
        self,
        product_id: str | None = None,
        limit: int = 100,
        since: datetime | None = None,
    ) -> list[dict]:
        """
        Query inspection history.

        Args:
            product_id: Filter by product (optional).
            limit: Maximum records to return.
            since: Only records after this timestamp.

        Returns:
            List of inspection record dicts.
        """
        return self.metadata_store.query_inspections(
            product_id=product_id,
            limit=limit,
            since=since,
        )

    def get_summary(self, product_id: str) -> dict:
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
        return self.metadata_store.get_inspection_summary(product_id)
