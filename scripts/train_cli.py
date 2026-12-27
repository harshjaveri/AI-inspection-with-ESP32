"""
CLI entry point for training a model.

Usage:
    python -m scripts.train_cli --product metal-washer
    python -m scripts.train_cli --product metal-washer --epochs 30 --backbone efficientnet_b0
    python -m scripts.train_cli --product metal-washer --type yolo --epochs 50
    python -m scripts.train_cli --product metal-washer --type yolo --yolo-mode defect
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app_factory import create_app
from config.settings import AppSettings
from models.data_models import TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an inspection model for a product."
    )
    parser.add_argument(
        "--product", required=True,
        help="Product ID (slug) to train a model for."
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs (default: 20, YOLO 50).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 32, YOLO 8).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--image-size", type=int, default=None, help="Image size (default: 224, YOLO 640).")
    parser.add_argument(
        "--backbone", default="resnet18",
        help="timm backbone name (e.g. resnet18, efficientnet_b0)."
    )
    parser.add_argument(
        "--type", choices=["classifier", "anomaly", "yolo"], default="classifier",
        help="Model type to train: 'classifier' (supervised), 'anomaly' (unsupervised PatchCore) or 'yolo' (detection)."
    )
    parser.add_argument(
        "--yolo-mode", choices=["item", "defect"], default="item",
        help="item: box each product as good/bad (auto-labelled). defect: box the defects (needs labels/)."
    )
    parser.add_argument("--weights", default="yolo11n.pt", help="YOLO starting weights.")
    parser.add_argument("--device", default="auto", help="Device (auto/cuda/mps/cpu).")
    parser.add_argument("--train-split", type=float, default=0.8, help="Train split ratio (default: 0.8).")
    parser.add_argument("--val-split", type=float, default=0.0, help="Validation split ratio (default: 0.0).")
    parser.add_argument("--test-split", type=float, default=0.2, help="Test split ratio (default: 0.2).")
    parser.add_argument(
        "--data-root", default="data",
        help="Data root directory."
    )

    args = parser.parse_args()
    is_yolo = args.type == "yolo"
    args.epochs = args.epochs or (50 if is_yolo else 20)
    args.batch_size = args.batch_size or (8 if is_yolo else 32)
    args.image_size = args.image_size or (640 if is_yolo else 224)

    # Create app
    settings = AppSettings(
        data_root=Path(args.data_root),
        models_root=Path(args.data_root) / "models",
        db_path=Path(args.data_root) / "metadata.db",
        device=args.device,
    )
    app = create_app(settings)

    # Verify product exists
    try:
        product = app.product_manager.get_product(args.product)
        print(f"\nProduct: {product.name} ({product.product_id})")
    except KeyError:
        print(f"\nError: Product '{args.product}' not found.")
        print("Available products:")
        for p in app.product_manager.list_products():
            print(f"  - {p.product_id} ({p.name})")
        sys.exit(1)

    # Show dataset info
    dataset_info = app.dataset_manager.get_dataset_info(args.product)
    print("\nDataset:")
    print(f"   Good images: {dataset_info.good_count}")
    print(f"   Bad images:  {dataset_info.bad_count}")
    print(f"   Total:       {dataset_info.total_count}")

    # Train
    try:
        if args.type == "anomaly":
            print("\nTraining unsupervised anomaly detector (PatchCore)...")
            print(f"   Backbone:   {args.backbone}")
            print(f"   Image size: {args.image_size}")
            model_info = app.training_engine.train_anomaly(
                product_id=args.product,
                backbone=args.backbone,
                image_size=args.image_size,
            )
        elif is_yolo:
            print(f"\nTraining YOLO detector ({args.yolo_mode} mode, {args.weights}, "
                  f"{args.epochs} epochs, {args.image_size}px)...")
            model_info = app.training_engine.train_yolo(
                product_id=args.product,
                mode=args.yolo_mode,
                weights=args.weights,
                epochs=args.epochs,
                image_size=args.image_size,
                batch_size=args.batch_size,
            )
            if args.yolo_mode == "item":
                preview = dataset_info.good_dir.parent / "yolo_dataset" / "autolabel_preview.jpg"
                print(f"\nCheck the automatic boxes: {preview}")
        else:
            config = TrainingConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                image_size=args.image_size,
                backbone=args.backbone,
                train_split=args.train_split,
                val_split=args.val_split,
                test_split=args.test_split,
            )
            print("\nTraining supervised classifier...")
            print(f"   Backbone:      {config.backbone}")
            print(f"   Epochs:        {config.epochs}")
            print(f"   Batch size:    {config.batch_size}")
            print(f"   Learning rate: {config.learning_rate}")
            print(f"   Image size:    {config.image_size}")
            print(f"   Split ratio:   Train {config.train_split*100:.0f}% / Val {config.val_split*100:.0f}% / Test {config.test_split*100:.0f}%")
            model_info = app.training_engine.train(
                product_id=args.product,
                config=config,
            )

        print("\nTraining complete.")
        print(f"   Model ID:     {model_info.model_id}")
        print(f"   Version:      v{model_info.version}")
        print(f"   Type:         {model_info.model_type}")
        print(f"   Status:       {model_info.status.value}")
        if model_info.metrics:
            m = model_info.metrics
            print("\nTest Metrics:")
            print(f"   Accuracy:     {m.accuracy:.4f}")
            print(f"   Precision:    {m.precision:.4f}")
            print(f"   Recall:       {m.recall:.4f}")
            print(f"   F1 Score:     {m.f1_score:.4f}")
            print(f"   Confusion:    {m.confusion_matrix}")
            if m.map50 is not None:
                print(f"   Box mAP50:    {m.map50:.4f}")
                print(f"   Box mAP50-95: {m.map50_95:.4f}")
                print(f"   Threshold:    {model_info.threshold:.2f} (calibrated on val)")

    except ValueError as e:
        print(f"\nTraining failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        raise


if __name__ == "__main__":
    main()
