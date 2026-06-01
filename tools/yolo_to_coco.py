#!/usr/bin/env python3
"""
YOLO-to-COCO Format Converter for SPAR-Det Kaggle Pipeline.

Converts a YOLO-format dataset (normalized .txt labels + data.yaml) into
the COCO JSON format expected by MMDetection/SPAR-Det.

Images are NOT copied — instead, symlinks are created under the output directory
to avoid duplicating large files and running out of Kaggle disk space.

Usage:
    python tools/yolo_to_coco.py \\
        --yolo-dir /kaggle/input/ai-tod-yolo \\
        --coco-dir /kaggle/working/coco_dataset

Output structure:
    <coco-dir>/
        annotations/
            instances_train2017.json
            instances_val2017.json
        train2017/     <- symlinks to original images
        val2017/       <- symlinks to original images
"""
import argparse
import glob
import json
import os
import yaml

from PIL import Image
from tqdm import tqdm


# Default AI-TOD categories if data.yaml is absent
AITOD_DEFAULT_CLASSES = [
    "airplane", "bridge", "storage-tank", "ship",
    "swimming-pool", "vehicle", "person", "wind-mill",
]


def load_categories(yolo_dir: str) -> list:
    """Load class names from data.yaml and return COCO category list."""
    yaml_path = os.path.join(yolo_dir, "data.yaml")
    if os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            return [{"id": int(k), "name": v, "supercategory": "none"} for k, v in names.items()]
        return [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(names)]

    print("[WARNING] data.yaml not found — using default AI-TOD categories.")
    return [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(AITOD_DEFAULT_CLASSES)]


def find_image_files(directory: str) -> list:
    """Recursively find all image files in a directory."""
    exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(files)


def resolve_split_dirs(yolo_dir: str, split: str):
    """Return (img_dir, label_dir), trying several common YOLO layouts."""
    # Layout A: images/<split>/ and labels/<split>/
    img_dir_a = os.path.join(yolo_dir, "images", split)
    label_dir_a = os.path.join(yolo_dir, "labels", split)
    if os.path.isdir(img_dir_a):
        return img_dir_a, label_dir_a

    # Layout B: <split>/ contains both images and labels
    flat_dir = os.path.join(yolo_dir, split)
    if os.path.isdir(flat_dir):
        return flat_dir, flat_dir

    return None, None


def convert_split(
    yolo_dir: str,
    coco_dir: str,
    split: str,
    categories: list,
) -> None:
    """Convert one split (train/val) and write the JSON annotation file."""
    img_dir, label_dir = resolve_split_dirs(yolo_dir, split)
    if img_dir is None:
        print(f"[SKIP] No directory found for split '{split}'. Skipping.")
        return

    image_files = find_image_files(img_dir)
    if not image_files:
        print(f"[SKIP] No images found in {img_dir}. Skipping split '{split}'.")
        return

    # Output directories
    coco_img_dir = os.path.join(coco_dir, f"{split}2017")
    os.makedirs(coco_img_dir, exist_ok=True)
    os.makedirs(os.path.join(coco_dir, "annotations"), exist_ok=True)

    coco_images = []
    coco_annotations = []
    ann_id = 0

    for img_id, img_path in enumerate(tqdm(image_files, desc=f"  {split}")):
        img_name = os.path.basename(img_path)
        symlink_dest = os.path.join(coco_img_dir, img_name)

        # Create symlink (skip if exists)
        if not os.path.exists(symlink_dest):
            os.symlink(os.path.abspath(img_path), symlink_dest)

        # Read image dimensions
        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception as exc:
            print(f"[WARNING] Cannot open {img_name}: {exc}")
            continue

        coco_images.append({
            "id": img_id,
            "file_name": img_name,
            "width": width,
            "height": height,
        })

        # Match label file
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(label_dir, f"{base_name}.txt")

        if not os.path.exists(label_path):
            continue  # image with no annotations is valid in COCO

        with open(label_path, "r") as lf:
            for line in lf:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                x_c, y_c, w, h = map(float, parts[1:5])

                # YOLO normalized (cx, cy, w, h) -> COCO absolute (x_min, y_min, w, h)
                x_min = (x_c - w / 2.0) * width
                y_min = (y_c - h / 2.0) * height
                abs_w = w * width
                abs_h = h * height

                coco_annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": class_id,
                    "bbox": [x_min, y_min, abs_w, abs_h],
                    "area": abs_w * abs_h,
                    "segmentation": [],
                    "iscrowd": 0,
                })
                ann_id += 1

    # Write JSON
    ann_file = os.path.join(coco_dir, "annotations", f"instances_{split}2017.json")
    coco_output = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": categories,
    }
    with open(ann_file, "w") as out_f:
        json.dump(coco_output, out_f, indent=2)

    print(f"  [OK] {split}: {len(coco_images)} images, {len(coco_annotations)} annotations -> {ann_file}")


def remap_configs(coco_dir: str, project_root: str) -> None:
    """Patch data_root in MMDet config files to point at the converted dataset."""
    import re

    configs_to_patch = [
        os.path.join(project_root, "configs", "_base_", "datasets", "aitod.py"),
        os.path.join(project_root, "configs", "_base_", "datasets", "visdrone.py"),
    ]
    for cfg_path in configs_to_patch:
        if not os.path.exists(cfg_path):
            print(f"[SKIP] Config not found: {cfg_path}")
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            content = f.read()
        new_content = re.sub(
            r"data_root\s*=\s*['\"].*?['\"]",
            f"data_root = '{coco_dir}/'",
            content,
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"  [OK] Patched data_root in: {cfg_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert YOLO dataset to COCO format.")
    parser.add_argument(
        "--yolo-dir",
        default="/kaggle/input/ai-tod-yolo",
        help="Root of the YOLO dataset (contains data.yaml, images/, labels/).",
    )
    parser.add_argument(
        "--coco-dir",
        default="/kaggle/working/coco_dataset",
        help="Output directory for the generated COCO dataset.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Dataset splits to convert (default: train val).",
    )
    parser.add_argument(
        "--remap-configs",
        action="store_true",
        help="Also patch data_root in MMDet config files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isdir(args.yolo_dir):
        raise FileNotFoundError(f"YOLO dataset directory not found: {args.yolo_dir}")

    print(f"\n📂 YOLO source : {args.yolo_dir}")
    print(f"📂 COCO output : {args.coco_dir}")
    print(f"📋 Splits      : {args.splits}\n")

    categories = load_categories(args.yolo_dir)
    print(f"Categories ({len(categories)}): {[c['name'] for c in categories]}\n")

    os.makedirs(args.coco_dir, exist_ok=True)
    for split in args.splits:
        convert_split(args.yolo_dir, args.coco_dir, split, categories)

    if args.remap_configs:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        print("\nPatching MMDet config files...")
        remap_configs(args.coco_dir, project_root)

    print("\n✅ YOLO-to-COCO conversion complete!")
