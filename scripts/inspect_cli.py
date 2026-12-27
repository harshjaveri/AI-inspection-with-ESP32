"""
CLI entry point for running inspection on images.

Usage:
    python -m scripts.inspect_cli --product metal-washer --image path/to/image.jpg
    python -m scripts.inspect_cli --product metal-washer --dir path/to/images/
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

import cv2

from app_factory import create_app
from config.settings import AppSettings
from core.detection_overlay import draw_detections
from ml.yolo_dataset import read_image
from ml.yolo_detector import decision_cutoffs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run visual inspection on images using a trained model."
    )
    parser.add_argument(
        "--product", required=True,
        help="Product ID (slug) to inspect with."
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single image to inspect."
    )
    parser.add_argument(
        "--dir", type=str, default=None,
        help="Path to a directory of images to inspect."
    )
    parser.add_argument(
        "--model-id", type=str, default=None,
        help="Specific model ID to use (defaults to latest)."
    )
    parser.add_argument("--save-dir", default=None, help="Save images with YOLO boxes drawn here.")
    parser.add_argument("--device", default="auto", help="Device (auto/cuda/mps/cpu).")
    parser.add_argument("--data-root", default="data", help="Data root directory.")

    args = parser.parse_args()

    if not args.image and not args.dir:
        print("Error: Please provide --image or --dir")
        sys.exit(1)

    # Create app
    settings = AppSettings(
        data_root=Path(args.data_root),
        models_root=Path(args.data_root) / "models",
        db_path=Path(args.data_root) / "metadata.db",
        device=args.device,
    )
    app = create_app(settings)

    # Find model
    if args.model_id:
        model_id = args.model_id
    else:
        latest = app.model_registry.get_latest_model(args.product)
        if latest is None:
            print(f"Error: No trained model found for product '{args.product}'.")
            print("Train a model first with: python -m scripts.train_cli --product", args.product)
            sys.exit(1)
        model_id = latest.model_id

    model_info = app.model_registry.get_model(model_id)
    # YOLO confidences need the model's own calibrated cutoff, not the softmax defaults
    cutoffs = (None, None)
    if model_info.model_type == "yolo":
        cutoffs = decision_cutoffs(model_info.training_config.yolo_mode, model_info.threshold)

    print(f"\nLoading model: {model_id}")
    app.inference_engine.load_model(model_id)

    # Collect images
    images: list[Path] = []
    if args.image:
        images.append(Path(args.image))
    if args.dir:
        img_dir = Path(args.dir)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images.extend(
            f for f in sorted(img_dir.iterdir())
            if f.is_file() and f.suffix.lower() in extensions
        )

    if not images:
        print("Error: No images found to inspect.")
        sys.exit(1)

    print(f"Inspecting {len(images)} image(s)...\n")

    # Run inspection
    summary = {"PASS": 0, "REJECT": 0, "REVIEW": 0}

    for img_path in images:
        prediction = app.inference_engine.predict(img_path)
        decision = app.decision_engine.decide(prediction, *cutoffs)

        summary[decision.value] += 1

        # Log the inspection
        app.inspection_logger.create_and_log(
            product_id=args.product,
            model_id=model_id,
            prediction=prediction,
            decision=decision,
            image_path=img_path,
        )

        tag = {"PASS": "[PASS]", "REJECT": "[REJECT]", "REVIEW": "[REVIEW]"}[decision.value]
        print(
            f"  {tag:8s} {img_path.name:40s} -> "
            f"{prediction.label} ({prediction.confidence:.1%})"
        )
        for d in prediction.detections or []:
            if d.confidence >= 0.25:
                print(f"           {d.label} {d.confidence:.1%} at {[round(v) for v in d.box]}")
        if args.save_dir and prediction.detections is not None:
            out_dir = Path(args.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            annotated = draw_detections(read_image(img_path), prediction.detections)
            cv2.imencode(".jpg", annotated)[1].tofile(str(out_dir / f"{img_path.stem}_yolo.jpg"))

    # Summary
    total = len(images)
    print(f"\n{'-' * 60}")
    print(f"Results: {total} inspected")
    print(f"  PASS:   {summary['PASS']:4d}  ({summary['PASS']/total:.0%})")
    print(f"  REJECT: {summary['REJECT']:4d}  ({summary['REJECT']/total:.0%})")
    print(f"  REVIEW: {summary['REVIEW']:4d}  ({summary['REVIEW']/total:.0%})")


if __name__ == "__main__":
    main()
