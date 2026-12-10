"""
Test TomatoDoc's photo rejection on a folder of images.

Usage (from the TomatoDoc project folder, with .venv active):

  # 1. Real tomato leaves: should almost never be rejected
  python3 backend/test_leaf_gate.py ai/dataset/raw/tomato/val

  # 2. Photos that are NOT tomato leaves: should almost always be rejected
  python3 backend/test_leaf_gate.py ~/nonleaf_test

Every image in the folder (and its subfolders) is checked with the same
logic the app uses. A CSV with one row per image is saved next to the
script output so you can look at the mistakes.
"""

from pathlib import Path
from collections import Counter
import csv
import sys

from PIL import Image, UnidentifiedImageError

import app as tomatodoc  # uses the exact same analyze() as the API

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    folder = Path(sys.argv[1]).expanduser()
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")

    paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not paths:
        sys.exit(f"No images found in {folder}")

    reasons = Counter()
    rows = []

    for number, path in enumerate(paths, start=1):
        try:
            image = Image.open(path).convert("RGB")
            image = image.resize(tomatodoc.IMAGE_SIZE, Image.BILINEAR)
        except (UnidentifiedImageError, OSError):
            print(f"Skipped unreadable file: {path}")
            continue

        result, rejection = tomatodoc.analyze(image)
        gate = result.get("gate", {})
        reasons[rejection or "accepted"] += 1

        rows.append({
            "file": str(path.relative_to(folder)),
            "decision": rejection or "accepted",
            "prediction": result.get("prediction", ""),
            "confidence": result.get("confidence", ""),
            "plant_ratio": gate.get("plant_ratio", ""),
            "tomato_prob": gate.get("tomato_prob", ""),
            "imagenet_label": gate.get("imagenet_label", ""),
            "imagenet_prob": gate.get("imagenet_prob", ""),
        })

        if number % 100 == 0:
            print(f"  checked {number}/{len(paths)}")

    total = sum(reasons.values())
    rejected = total - reasons["accepted"]

    out_csv = Path.cwd() / f"leaf_gate_results_{folder.name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 50)
    print(f"LEAF GATE TEST: {folder}")
    print("=" * 50)
    print(f"Images checked: {total}")
    print(f"Accepted: {reasons['accepted']} ({reasons['accepted'] / total:.2%})")
    print(f"Rejected: {rejected} ({rejected / total:.2%})")
    for reason in ("no_leaf", "not_tomato", "animal", "unclear"):
        print(f"  {reason}: {reasons[reason]}")
    print(f"\nLeaf check mode: {tomatodoc.leaf_gate.gate_mode()}")
    print(f"Thresholds: plant ratio >= {tomatodoc.leaf_gate.MIN_PLANT_RATIO}, "
          f"tomato prob >= {tomatodoc.leaf_gate.TOMATO_MIN_PROB}, "
          f"animal prob >= {tomatodoc.leaf_gate.ANIMAL_MIN_PROB} (fallback), "
          f"disease confidence >= {tomatodoc.MIN_DISEASE_CONFIDENCE}")
    print(f"Per-image results: {out_csv}")


if __name__ == "__main__":
    main()