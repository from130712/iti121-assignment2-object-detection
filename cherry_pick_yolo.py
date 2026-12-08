"""
cherry_pick_yolo.py
Automated 80-image selector (60 target + 20 spare buffer) for Roboflow YOLOv8 datasets.

Filters out:
  - Missing labels or > max_boxes objects per image (default: 3, to save labeling time)
  - Tiny bounding boxes (< 1.5% image area or < 24px side)
  - Blurry frames (Laplacian variance)
  - Severely under/over-exposed frames
  - Illustrations, cartoons, diagrams, and white-background clipart
  - Near-duplicate images (perceptual difference hash / dHash)

Selects 80 diverse, sharp real-world photos across scale & aspect-ratio bins, copies
them into ready-to-upload Roboflow folders (with remapped labels + images-only),
and generates a contact sheet for a 10-second visual check.

Usage (Windows PowerShell):
    python cherry_pick_yolo.py --watches "C:\\Users\\from1\\Downloads\\wrist-watch.v1i.yolov8" --glasses "C:\\Users\\from1\\Downloads\\Glasses.v1i.yolov8"
"""

import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for near-duplicate detection."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum(1 << i for i, v in enumerate(diff.flatten()) if v)


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def is_diagram_or_clipart(img_bgr: np.ndarray, gray: np.ndarray) -> bool:
    """Detect line-art, diagrams, cartoons, and white-background clipart."""
    white_ratio = float(np.mean(gray > 240))
    if white_ratio > 0.55:
        return True
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    if white_ratio > 0.35 and mean_sat < 22.0:
        return True
    # Catch colored flat-fill cartoons/illustrations (e.g. WikiHow drawings)
    small_gray = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    grad = np.abs(cv2.Sobel(small_gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(small_gray, cv2.CV_32F, 0, 1, ksize=3)
    )
    flat_pct = float(np.mean(grad < 12.0))
    if flat_pct > 0.46:
        return True
    return False


def find_image_label_pairs(root: Path):
    """Recursively find all images and matching YOLO .txt label files under root."""
    pairs = []
    for img_path in sorted(root.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if img_path.parent.name == "images":
            lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        else:
            lbl_path = img_path.with_suffix(".txt")
        pairs.append((img_path, lbl_path if lbl_path.exists() else None))
    return pairs


def parse_yolo_boxes(lbl_path: Path, img_w: int, img_h: int):
    """Return list of (cls_id, xc, yc, w, h, area, min_px) from YOLO label file."""
    boxes = []
    if lbl_path is None or not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        area = w * h
        min_px = min(w * img_w, h * img_h)
        boxes.append((cls_id, xc, yc, w, h, area, min_px))
    return boxes


def make_contact_sheet(image_paths, out_path: Path, cols: int = 10, thumb=(240, 180)):
    rows = max(1, (len(image_paths) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * thumb[0], rows * thumb[1]), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for idx, p in enumerate(image_paths):
        r, c = divmod(idx, cols)
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail(thumb)
                x0 = c * thumb[0] + (thumb[0] - im.width) // 2
                y0 = r * thumb[1] + (thumb[1] - im.height) // 2
                sheet.paste(im, (x0, y0))
        except Exception:
            pass
        draw.text((c * thumb[0] + 6, r * thumb[1] + 4), str(idx + 1), fill=(255, 220, 80))
    sheet.save(out_path, quality=90)


def select_clean_images(
    dataset_root: Path,
    out_dir: Path,
    class_name: str,
    target_count: int = 80,
    max_boxes: int = 3,
    min_sharpness: float = 60.0,
    min_box_area: float = 0.015,
    min_box_px: float = 24.0,
    dup_hamming: int = 6,
    skip_diagrams: bool = True,
):
    pairs = find_image_label_pairs(dataset_root)
    if not pairs:
        print(f"[WARN] No images found under {dataset_root}")
        return

    candidates = []
    skipped = {
        "no_label": 0,
        "too_many_boxes": 0,
        "tiny_box": 0,
        "blurry": 0,
        "exposure": 0,
        "diagram_or_clipart": 0,
        "unreadable": 0,
    }

    for img_path, lbl_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            skipped["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        boxes = parse_yolo_boxes(lbl_path, w, h)
        if not boxes:
            skipped["no_label"] += 1
            continue
        if len(boxes) > max_boxes:
            skipped["too_many_boxes"] += 1
            continue

        max_area = max(b[5] for b in boxes)
        max_min_px = max(b[6] for b in boxes)
        if max_area < min_box_area or max_min_px < min_box_px:
            skipped["tiny_box"] += 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        if mean_luma < 35.0 or mean_luma > 235.0:
            skipped["exposure"] += 1
            continue

        if skip_diagrams and is_diagram_or_clipart(img, gray):
            skipped["diagram_or_clipart"] += 1
            continue

        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < min_sharpness:
            skipped["blurry"] += 1
            continue

        if max_area >= 0.25:
            scale_bin = "closeup"
        elif max_area >= 0.06:
            scale_bin = "medium"
        else:
            scale_bin = "wide"

        lead = max(boxes, key=lambda b: b[5])
        aspect = lead[3] / max(lead[4], 1e-6)
        aspect_bin = "wide_box" if aspect > 1.35 else ("tall_box" if aspect < 0.75 else "square_box")
        multi_bin = "multi" if len(boxes) > 1 else "single"

        candidates.append({
            "img": img_path,
            "lbl": lbl_path,
            "boxes": boxes,
            "sharpness": sharpness,
            "hash": dhash(gray),
            "bin": (scale_bin, aspect_bin, multi_bin),
        })

    bins = {}
    for c in candidates:
        bins.setdefault(c["bin"], []).append(c)
    for b in bins.values():
        b.sort(key=lambda x: x["sharpness"], reverse=True)

    selected = []
    seen_hashes = []
    bin_keys = sorted(bins.keys())
    dup_skipped = 0

    while len(selected) < target_count and any(bins.values()):
        progressed = False
        for k in bin_keys:
            if len(selected) >= target_count:
                break
            while bins[k]:
                cand = bins[k].pop(0)
                if any(hamming_dist(cand["hash"], h) <= dup_hamming for h in seen_hashes):
                    dup_skipped += 1
                    continue
                selected.append(cand)
                seen_hashes.append(cand["hash"])
                progressed = True
                break
        if not progressed:
            break

    with_lbl_img = out_dir / f"picked_{class_name}_with_labels" / "images"
    with_lbl_txt = out_dir / f"picked_{class_name}_with_labels" / "labels"
    img_only_dir = out_dir / f"picked_{class_name}_images_only"
    for d in (with_lbl_img, with_lbl_txt, img_only_dir):
        d.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(selected, 1):
        new_stem = f"pub_{class_name}_{idx:03d}_{item['img'].stem[:24]}"
        ext = item["img"].suffix.lower()
        shutil.copy2(item["img"], with_lbl_img / f"{new_stem}{ext}")
        shutil.copy2(item["img"], img_only_dir / f"{new_stem}{ext}")

        remapped_lines = []
        for _, xc, yc, bw, bh, _, _ in item["boxes"]:
            remapped_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (with_lbl_txt / f"{new_stem}.txt").write_text("\n".join(remapped_lines) + "\n", encoding="utf-8")

    yaml_text = f"nc: 1\nnames: ['{class_name}']\n"
    (out_dir / f"picked_{class_name}_with_labels" / "data.yaml").write_text(yaml_text, encoding="utf-8")

    sheet_path = out_dir / f"contact_sheet_{class_name}.jpg"
    make_contact_sheet([s["img"] for s in selected], sheet_path)

    print(f"\n=== {class_name.upper()} ===")
    print(f"Scanned: {len(pairs)} | Skipped: {skipped} | Near-dups skipped: {dup_skipped}")
    print(f"Selected: {len(selected)} -> {out_dir}")
    print(f"Contact sheet: {sheet_path}")


def main():
    parser = argparse.ArgumentParser(description="Cherry-pick 80 clean diverse YOLO photos per class.")
    parser.add_argument("--glasses", type=Path, help="Path to unzipped eyeglasses dataset root")
    parser.add_argument("--watches", type=Path, help="Path to unzipped wristwatch dataset root")
    parser.add_argument("--out", type=Path, default=Path("./cherry_picked_output"), help="Output directory")
    parser.add_argument("--count", type=int, default=80, help="Images to select per class (default: 80)")
    parser.add_argument("--max-boxes", type=int, default=3, help="Max objects allowed per image (default: 3)")
    parser.add_argument("--allow-diagrams", action="store_true", help="Keep diagrams/cartoons/clipart")
    args = parser.parse_args()

    if args.glasses:
        select_clean_images(
            args.glasses, args.out, "eyeglasses",
            target_count=args.count, max_boxes=args.max_boxes,
            skip_diagrams=not args.allow_diagrams,
        )
    if args.watches:
        select_clean_images(
            args.watches, args.out, "wristwatch",
            target_count=args.count, max_boxes=args.max_boxes,
            skip_diagrams=not args.allow_diagrams,
        )


if __name__ == "__main__":
    main()