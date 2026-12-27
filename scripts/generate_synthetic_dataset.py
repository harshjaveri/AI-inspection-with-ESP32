"""
Synthetic Dataset Generator for Visual Inspection Platform.

Generates realistic sample GOOD and BAD images for test products:
- metal-washer: Concentric metallic ring with optional scratches, rust, or cracks.
- pcb-board: Circuit board pattern with optional solder bridges or broken traces.
- solar-cell: Blue silicon cell grid with optional micro-cracks or dark dead spots.

Usage:
    python -m scripts.generate_synthetic_dataset --product metal-washer --good 25 --bad 25
    python -m scripts.generate_synthetic_dataset --all
"""

from __future__ import annotations

import argparse
import math
import random
import cv2
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

from app_factory import create_app
from ml.yolo_dataset import to_yolo_line


DEFECT_TYPES = {
    "metal-washer": ["scratch", "rust", "crack", "dent"],
    "pcb-board": ["solder_bridge", "burnt_spot", "scratched_trace"],
    "solar-cell": ["microcrack", "dead_spot", "broken_busbar"],
}


def create_metallic_texture(size: int = 300) -> Image.Image:
    """Generate subtle metallic noise background."""
    arr = np.random.normal(180, 15, (size, size)).astype(np.uint8)
    img = Image.fromarray(arr, mode='L')
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    return img.convert('RGB')


def draw_metal_washer(is_bad: bool, size: int = 300, defect: str | None = None) -> Image.Image:
    """Draw a synthetic metal washer image."""
    img = create_metallic_texture(size)
    draw = ImageDraw.Draw(img)
    center = size // 2
    r_outer = size // 2 - 30
    r_inner = size // 6

    # Draw dark background around washer
    bg_mask = Image.new('L', (size, size), 0)
    bg_draw = ImageDraw.Draw(bg_mask)
    bg_draw.ellipse([center - r_outer, center - r_outer, center + r_outer, center + r_outer], fill=255)
    
    # Outer ring shadow / highlight
    draw.ellipse([center - r_outer, center - r_outer, center + r_outer, center + r_outer], outline=(220, 220, 230), width=4)
    draw.ellipse([center - r_outer + 3, center - r_outer + 3, center + r_outer - 3, center + r_outer - 3], outline=(90, 90, 100), width=2)

    # Cut inner hole (black background)
    draw.ellipse([center - r_inner, center - r_inner, center + r_inner, center + r_inner], fill=(30, 32, 35), outline=(120, 120, 130), width=3)

    # Outer background area dark table
    dark_bg = Image.new('RGB', (size, size), (25, 28, 32))
    img = Image.composite(img, dark_bg, bg_mask)
    draw = ImageDraw.Draw(img)

    if is_bad:
        defect_type = defect or random.choice(DEFECT_TYPES["metal-washer"])
        if defect_type == "scratch":
            # Draw bright metallic scratch lines across body
            for _ in range(random.randint(2, 5)):
                x1 = random.randint(center - r_outer + 15, center + r_outer - 15)
                y1 = random.randint(center - r_outer + 15, center + r_outer - 15)
                x2 = x1 + random.randint(-40, 40)
                y2 = y1 + random.randint(-40, 40)
                draw.line([(x1, y1), (x2, y2)], fill=(255, 240, 220), width=random.randint(2, 4))
        elif defect_type == "rust":
            # Draw brownish rust spots
            for _ in range(random.randint(3, 8)):
                rx = random.randint(center - r_outer + 30, center + r_outer - 30)
                ry = random.randint(center - r_outer + 30, center + r_outer - 30)
                rw = random.randint(8, 22)
                draw.ellipse([rx - rw, ry - rw, rx + rw, ry + rw], fill=(160, 60, 20), outline=(100, 30, 10))
        elif defect_type == "crack":
            # Jagged dark crack line
            cx, cy = center + random.randint(-40, 40), center + random.randint(-40, 40)
            points = [(cx, cy)]
            for _ in range(5):
                cx += random.randint(-15, 15)
                cy += random.randint(-15, 15)
                points.append((cx, cy))
            draw.line(points, fill=(10, 10, 10), width=3)
        elif defect_type == "dent":
            # Chunk missing from outer edge
            angle = random.uniform(0, 2 * math.pi)
            dx = int(center + r_outer * math.cos(angle))
            dy = int(center + r_outer * math.sin(angle))
            draw.ellipse([dx - 18, dy - 18, dx + 18, dy + 18], fill=(25, 28, 32))

    return img


def draw_pcb_board(is_bad: bool, size: int = 300, defect: str | None = None) -> Image.Image:
    """Draw a synthetic PCB board image."""
    img = Image.new('RGB', (size, size), (15, 85, 45))  # Classic PCB green
    draw = ImageDraw.Draw(img)

    # Grid of solder pads (gold/copper)
    pad_color = (212, 175, 55)
    pads = []
    for x in range(40, size - 30, 45):
        for y in range(40, size - 30, 45):
            draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=pad_color, outline=(240, 210, 90), width=2)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(30, 30, 30))
            pads.append((x, y))

    # Copper trace lines
    for i in range(len(pads) - 1):
        if random.random() > 0.4:
            p1 = pads[i]
            p2 = pads[i + 1]
            draw.line([p1, (p2[0], p1[1]), p2], fill=(40, 130, 75), width=3)

    if is_bad:
        defect = defect or random.choice(DEFECT_TYPES["pcb-board"])
        if defect == "solder_bridge":
            # Accidental solder blob connecting 2 pads
            if len(pads) >= 2:
                p1, p2 = random.sample(pads, 2)
                draw.line([p1, p2], fill=(180, 185, 190), width=7)
                draw.ellipse([p1[0]-6, p1[1]-6, p1[0]+6, p1[1]+6], fill=(180, 185, 190))
        elif defect == "burnt_spot":
            # Dark burnt circle
            bx, by = random.randint(50, size - 50), random.randint(50, size - 50)
            draw.ellipse([bx - 20, by - 20, bx + 20, by + 20], fill=(25, 20, 15), outline=(80, 50, 20), width=2)
        elif defect == "scratched_trace":
            # White/bright scratch ruining board traces
            draw.line([(30, 30), (size - 30, size - 30)], fill=(220, 220, 210), width=3)

    return img


def draw_solar_cell(is_bad: bool, size: int = 300, defect: str | None = None) -> Image.Image:
    """Draw a synthetic solar cell image."""
    img = Image.new('RGB', (size, size), (20, 50, 120))  # Solar blue
    draw = ImageDraw.Draw(img)

    # Vertical busbars
    for x in [75, 150, 225]:
        draw.line([(x, 10), (x, size - 10)], fill=(210, 215, 220), width=4)

    # Horizontal fine grid fingers
    for y in range(20, size - 10, 15):
        draw.line([(10, y), (size - 10, y)], fill=(120, 150, 200), width=1)

    if is_bad:
        defect = defect or random.choice(DEFECT_TYPES["solar-cell"])
        if defect == "microcrack":
            # Zig-zag white crack
            x, y = random.randint(40, size - 40), random.randint(40, size - 40)
            pts = [(x, y)]
            for _ in range(6):
                x += random.randint(-20, 20)
                y += random.randint(-20, 20)
                pts.append((x, y))
            draw.line(pts, fill=(245, 245, 250), width=2)
        elif defect == "dead_spot":
            # Inactive dark patch
            dx, dy = random.randint(60, size - 60), random.randint(60, size - 60)
            draw.ellipse([dx - 25, dy - 25, dx + 25, dy + 25], fill=(10, 15, 30))
        elif defect == "broken_busbar":
            # Gap in busbar
            bx = 150
            by = random.randint(50, size - 80)
            draw.rectangle([bx - 4, by, bx + 4, by + 30], fill=(20, 50, 120))

    return img


PRODUCT_DRAWERS = {
    "metal-washer": draw_metal_washer,
    "pcb-board": draw_pcb_board,
    "solar-cell": draw_solar_cell,
}


def draw_labelled_defect(product_id: str) -> tuple[Image.Image, str, list[str]]:
    """
    Draw a defective part and its true YOLO boxes.

    The part is drawn twice from one seed, clean and defective; whatever pixels
    differ are the defect. Returns (image, defect type, YOLO label lines).
    """
    drawer = PRODUCT_DRAWERS[product_id]
    names = DEFECT_TYPES[product_id]
    defect = random.choice(names)
    while True:
        seed = random.randrange(2**32)
        images = []
        for is_bad in (False, True):
            random.seed(seed)
            np.random.seed(seed)
            images.append(drawer(is_bad, defect=defect) if is_bad else drawer(False))
        random.seed(seed + 1)
        clean, bad = (np.asarray(i, dtype=np.int16) for i in images)
        mask = (np.abs(bad - clean).max(axis=2) > 12).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        h, w = mask.shape
        lines = [
            to_yolo_line(names.index(defect), (x, y, x + bw, y + bh), w, h)
            for x, y, bw, bh, area in stats[1:] if area >= 80
        ]
        if lines:  # a defect can land invisibly, e.g. a crack inside the hole
            return images[1], defect, lines


def generate_dataset_for_product(
    app,
    product_id: str,
    good_count: int = 20,
    bad_count: int = 20
) -> None:
    """Ensure product exists and populate synthetic GOOD and BAD images."""
    try:
        product = app.product_mgr.get_product(product_id)
    except KeyError:
        display_name = product_id.replace('-', ' ').title()
        product = app.product_mgr.create_product(
            name=display_name,
            description=f"Automated visual quality control for {display_name}."
        )

    drawer = PRODUCT_DRAWERS[product_id]
    print(f"Generating synthetic dataset for product '{product.id}' ({product.name})...")

    # Generate Good images
    for i in range(1, good_count + 1):
        img = drawer(is_bad=False)
        filename = f"good_sample_{i:03d}.png"
        app.dataset_mgr.add_image(product.id, "GOOD", img, filename)

    # Generate Bad images
    labels_dir = app.dataset_mgr.file_storage.get_product_root(product.id) / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / "classes.txt").write_text("\n".join(DEFECT_TYPES[product_id]), encoding="utf-8")
    for i in range(1, bad_count + 1):
        img, _, lines = draw_labelled_defect(product_id)
        filename = f"bad_sample_{i:03d}.png"
        app.dataset_mgr.add_image(product.id, "BAD", img, filename)
        (labels_dir / f"bad_sample_{i:03d}.txt").write_text("\n".join(lines), encoding="utf-8")

    summary = app.dataset_mgr.get_dataset_summary(product.id)
    print(f"[OK] Product '{product.id}': Total {summary.total_images} images (GOOD: {summary.good_count}, BAD: {summary.bad_count}).")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic GOOD/BAD visual dataset.")
    parser.add_argument("--product", type=str, default="metal-washer", choices=list(PRODUCT_DRAWERS.keys()), help="Product ID")
    parser.add_argument("--good", type=int, default=20, help="Number of GOOD images")
    parser.add_argument("--bad", type=int, default=20, help="Number of BAD images")
    parser.add_argument("--all", action="store_true", help="Generate datasets for all built-in test products")

    args = parser.parse_args()
    app = create_app()

    if args.all:
        for pid in PRODUCT_DRAWERS:
            generate_dataset_for_product(app, pid, args.good, args.bad)
    else:
        generate_dataset_for_product(app, args.product, args.good, args.bad)

    print("\nDataset generation complete! You can now train a model via CLI or Streamlit app.")


if __name__ == "__main__":
    main()
