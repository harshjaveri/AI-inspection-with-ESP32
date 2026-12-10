"""
Application Factory — Single composition root for the platform.

This is the ONLY place where all modules are wired together.
Every entry point (CLI, Streamlit, tests) calls create_app()
to get a fully-configured set of services.
"""

from __future__ import annotations

from config.logging_config import setup_logging
from config.settings import AppSettings
from core.dataset_manager import DatasetManager
from core.dataset_validator import DatasetValidator
from core.decision_engine import DecisionEngine
from core.inference_engine import InferenceEngine
from core.inspection_engine import InspectionEngine
from core.inspection_logger import InspectionLogger
from core.model_registry import ModelRegistry
from core.product_manager import ProductManager
from core.training_engine import TrainingEngine
from storage.file_storage import FileStorage
from storage.metadata_store import MetadataStore


class App:
    """Container for all application services."""

    def __init__(
        self,
        settings: AppSettings,
        product_manager: ProductManager,
        dataset_manager: DatasetManager,
        dataset_validator: DatasetValidator,
        training_engine: TrainingEngine,
        model_registry: ModelRegistry,
        inference_engine: InferenceEngine,
        decision_engine: DecisionEngine,
        inspection_logger: InspectionLogger,
        inspection_engine: InspectionEngine,
    ) -> None:
        self.settings = settings
        self.product_manager = product_manager
        self.dataset_manager = dataset_manager
        self.dataset_validator = dataset_validator
        self.training_engine = training_engine
        self.model_registry = model_registry
        self.inference_engine = inference_engine
        self.decision_engine = decision_engine
        self.inspection_logger = inspection_logger
        self.inspection_engine = inspection_engine

    @property
    def product_mgr(self) -> ProductManager:
        return self.product_manager

    @property
    def dataset_mgr(self) -> DatasetManager:
        return self.dataset_manager

    @property
    def trainer(self) -> TrainingEngine:
        return self.training_engine


def create_app(settings: AppSettings | None = None) -> App:
    """
    Wire all components together and return an App instance.

    This is the single composition root for the entire application.
    All dependencies flow downward — no circular imports, no globals.

    Args:
        settings: Optional custom settings. Uses defaults if None.

    Returns:
        Fully-configured App with all services ready to use.
    """
    settings = settings or AppSettings()
    settings.ensure_directories()

    # Initialize logging
    setup_logging(log_dir=settings.logs_root)

    # ── Storage layer ─────────────────────────────────────────
    file_storage = FileStorage(data_root=settings.data_root)
    metadata_store = MetadataStore(db_path=settings.db_path)

    # ── Core services ─────────────────────────────────────────
    product_manager = ProductManager(
        data_root=settings.data_root,
        metadata_store=metadata_store,
        file_storage=file_storage,
    )

    dataset_manager = DatasetManager(
        data_root=settings.data_root,
        file_storage=file_storage,
    )

    dataset_validator = DatasetValidator(
        min_images_per_class=settings.min_images_per_class,
        max_balance_ratio=settings.max_class_imbalance_ratio,
        min_resolution=settings.min_image_resolution,
    )

    model_registry = ModelRegistry(
        models_root=settings.models_root,
        metadata_store=metadata_store,
    )

    training_engine = TrainingEngine(
        dataset_manager=dataset_manager,
        dataset_validator=dataset_validator,
        model_registry=model_registry,
        device=settings.device,
    )

    inference_engine = InferenceEngine(
        model_registry=model_registry,
        device=settings.device,
    )

    decision_engine = DecisionEngine(
        pass_threshold=settings.pass_threshold,
        reject_threshold=settings.reject_threshold,
    )

    inspection_logger = InspectionLogger(
        metadata_store=metadata_store,
    )

    high_level_inspection_engine = InspectionEngine(
        model_registry=model_registry,
        inference_engine=inference_engine,
        decision_engine=decision_engine,
    )

    return App(
        settings=settings,
        product_manager=product_manager,
        dataset_manager=dataset_manager,
        dataset_validator=dataset_validator,
        training_engine=training_engine,
        model_registry=model_registry,
        inference_engine=inference_engine,
        decision_engine=decision_engine,
        inspection_logger=inspection_logger,
        inspection_engine=high_level_inspection_engine,
    )
