"""
YOLO dataset builder — turns a product's GOOD/BAD folders into YOLO format.

item mode:   one box per image, found automatically by separating the product
             from a plain background. Images where no product can be isolated
             are skipped, never guessed.
defect mode: BAD images use labels/<image-stem>.txt in standard YOLO format plus
             labels/classes.txt. GOOD images become empty-label backgrounds.
             BAD images without a label file are skipped: training on them would
             teach YOLO that their defects are normal.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.logging_config import get_logger
from ml.yolo_detector import ITEM_CLASSES

logger = get_logger(__name__)

Box = tuple[float, float, float, float]
SPLITS = ("train", "val", "test")
MIN_PER_CLASS = 5


@dataclass
class YoloDataset:
    """What was built, and what was left out."""
    yaml_path: Path
    mode: str
    class_names: list[str]
    # split -> [(image path, "good" | "bad")]
    splits: dict[str, list[tuple[Path, str]]]
    skipped: list[str] = field(default_factory=list)
    duplicates: int = 0
    preview_path: Optional[Path] = None


def read_image(path: Path) -> Optional[np.ndarray]:
    """cv2.imread that also survives non-ASCII paths on Windows."""
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def find_item_box(image_bgr: np.ndarray) -> Optional[Box]:
    """
    Locate the product on a plain background; returns (x1, y1, x2, y2) pixels.

    Background colour is taken from the image border, so the product must not
    cover most of the edge. Returns None when nothing stands out.
    """
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]

    m = max(2, int(min(sh, sw) * 0.03))
    border = np.concatenate([
        lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3),
        lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3),
    ])
    background = np.median(border, axis=0)
    dist = np.clip(np.linalg.norm(lab - background, axis=2), 0, 255).astype(np.uint8)

    # Must beat Otsu, a minimum contrast, and the background's own texture.
    otsu, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    noise = float(np.percentile(np.linalg.norm(border - background, axis=1), 90))
    mask = (dist > max(min(otsu, 40.0), 12.0, noise * 1.5)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    parts = stats[1:]
    largest = parts[:, cv2.CC_STAT_AREA].max()
    if largest < 0.004 * sh * sw:
        return None
    # Keep large secondary parts: a pen's cap and body can separate.
    parts = parts[parts[:, cv2.CC_STAT_AREA] >= 0.15 * largest]
    x1, y1 = parts[:, cv2.CC_STAT_LEFT].min(), parts[:, cv2.CC_STAT_TOP].min()
    x2 = (parts[:, cv2.CC_STAT_LEFT] + parts[:, cv2.CC_STAT_WIDTH]).max()
    y2 = (parts[:, cv2.CC_STAT_TOP] + parts[:, cv2.CC_STAT_HEIGHT]).max()
    if (x2 - x1) > 0.97 * sw and (y2 - y1) > 0.97 * sh:
        return None  # whole frame: nothing was isolated
    return (
        max(0.0, x1 / scale), max(0.0, y1 / scale),
        min(float(w), x2 / scale), min(float(h), y2 / scale),
    )


def to_yolo_line(class_idx: int, box: Box, width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    return (
        f"{class_idx} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
    )


def read_label_lines(path: Path, num_classes: int) -> list[str]:
    """Read and validate a YOLO detection label file; raises ValueError if malformed."""
    lines = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        try:
            cls_idx, coords = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            raise ValueError(f"{path.name} line {n}: not numeric: '{raw}'") from None
        if len(coords) != 4:
            raise ValueError(f"{path.name} line {n}: expected 'class x y w h', got '{raw}'")
        if not 0 <= cls_idx < num_classes:
            raise ValueError(f"{path.name} line {n}: class {cls_idx} is not in classes.txt")
        if not all(0.0 <= v <= 1.0 for v in coords) or coords[2] <= 0 or coords[3] <= 0:
            raise ValueError(f"{path.name} line {n}: values must be normalised to 0-1")
        lines.append(raw.strip())
    return lines


def _split(items: list, val: float, test: float, rng: random.Random) -> dict[str, list]:
    """Shuffle and split, guaranteeing at least one val and one test sample."""
    items = items.copy()
    rng.shuffle(items)
    n_val, n_test = max(1, round(len(items) * val)), max(1, round(len(items) * test))
    return {
        "val": items[:n_val],
        "test": items[n_val:n_val + n_test],
        "train": items[n_val + n_test:],
    }


def _save_preview(samples: list[tuple[Path, Box, str]], out_path: Path, limit: int = 24) -> None:
    """Contact sheet of auto-labelled boxes, half per class, for a human to check."""
    half = limit // 2
    chosen = [s for s in samples if s[2] == "good"][:half] + [s for s in samples if s[2] == "bad"][:half]
    tile, cols = 200, 6
    rows = -(-len(chosen) // cols)
    sheet = np.full((rows * tile, cols * tile, 3), 40, np.uint8)
    for i, (path, box, label) in enumerate(chosen):
        img = read_image(path)
        color = (0, 200, 0) if label == "good" else (0, 0, 230)
        s = (tile - 8) / max(img.shape[:2])
        thumb = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        x1, y1, x2, y2 = (int(v * s) for v in box)
        cv2.rectangle(thumb, (x1, y1), (x2, y2), color, 2)
        r, c = divmod(i, cols)
        y0, x0 = r * tile + 4, c * tile + 4
        sheet[y0:y0 + thumb.shape[0], x0:x0 + thumb.shape[1]] = thumb
    cv2.imencode(".jpg", sheet)[1].tofile(str(out_path))


def build_yolo_dataset(
    good_images: list[Path],
    bad_images: list[Path],
    labels_dir: Path,
    out_dir: Path,
    mode: str = "item",
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> YoloDataset:
    """Write images/, labels/ and data.yaml under out_dir (replaced if present)."""
    if mode not in ("item", "defect"):
        raise ValueError(f"mode must be 'item' or 'defect', got '{mode}'")
    if val <= 0 or test <= 0 or val + test >= 0.8:
        raise ValueError(f"YOLO needs separate val and test splits (val={val}, test={test})")

    class_names = ITEM_CLASSES
    if mode == "defect":
        classes_file = Path(labels_dir) / "classes.txt"
        if not classes_file.is_file():
            raise ValueError(f"Defect mode needs {classes_file} with one defect name per line")
        class_names = [c.strip() for c in classes_file.read_text(encoding="utf-8").splitlines() if c.strip()]
        if not class_names:
            raise ValueError(f"{classes_file} is empty")
        if {c.lower() for c in class_names} & set(ITEM_CLASSES):
            raise ValueError("Defect classes must be defect types, not 'good'/'bad' (use item mode)")

    samples: dict[str, list[tuple[Path, list[str]]]] = {"good": [], "bad": []}
    boxes: list[tuple[Path, Box, str]] = []
    skipped: list[str] = []
    seen: dict[str, str] = {}
    duplicates = 0

    for label, paths in (("good", good_images), ("bad", bad_images)):
        for path in paths:
            # An identical file in train and test would inflate the score.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"{path.name} is in both good/ and bad/. Remove one copy.")
                duplicates += 1
                continue
            seen[digest] = label

            image = read_image(path)
            if image is None:
                skipped.append(f"{label}/{path.name}: unreadable")
                continue

            if mode == "item":
                box = find_item_box(image)
                if box is None:
                    skipped.append(f"{label}/{path.name}: product not separable from background")
                    continue
                h, w = image.shape[:2]
                lines = [to_yolo_line(ITEM_CLASSES.index(label), box, w, h)]
                boxes.append((path, box, label))
            elif label == "good":
                lines = []
            else:
                label_file = Path(labels_dir) / f"{path.stem}.txt"
                lines = read_label_lines(label_file, len(class_names)) if label_file.is_file() else []
                if not lines:
                    skipped.append(f"bad/{path.name}: no boxes in labels/{label_file.name}")
                    continue
            samples[label].append((path, lines))

    for label, found in samples.items():
        if len(found) < MIN_PER_CLASS:
            raise ValueError(
                f"Only {len(found)} usable {label.upper()} images (need {MIN_PER_CLASS}). "
                f"Skipped: {'; '.join(skipped[:5]) or 'none'}"
            )

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True)
        (out_dir / "labels" / split).mkdir(parents=True)

    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, str]]] = {s: [] for s in SPLITS}
    for label, found in samples.items():
        for split, items in _split(found, val, test, rng).items():
            for i, (path, lines) in enumerate(items):
                # Indexed name: a.jpg and a.png would otherwise share one label file.
                stem = f"{label}_{i:05d}_{path.stem}"
                dest = out_dir / "images" / split / f"{stem}{path.suffix.lower()}"
                shutil.copy2(path, dest)
                text = "\n".join(lines)
                (out_dir / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")
                splits[split].append((dest, label))

    # JSON strings are valid YAML, so odd paths and names stay correctly quoted.
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {json.dumps(str(out_dir.resolve()))}\n"
        + "".join(f"{s}: images/{s}\n" for s in SPLITS)
        + "names:\n"
        + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(class_names)),
        encoding="utf-8",
    )

    preview = None
    if boxes:
        preview = out_dir / "autolabel_preview.jpg"
        _save_preview(boxes, preview)

    logger.info(
        "YOLO %s dataset: train=%d val=%d test=%d, skipped=%d, duplicates=%d",
        mode, *(len(splits[s]) for s in SPLITS), len(skipped), duplicates,
    )
    return YoloDataset(yaml_path, mode, class_names, splits, skipped, duplicates, preview)
