"""Build the V5 disease dataset: Kaggle tomato images + PlantDoc real-world photos.

Output:
  ai/dataset/v5/train/<class>/   Kaggle train + PlantDoc train (85%, repeated)
  ai/dataset/v5/val/<class>/     Kaggle val   + PlantDoc train (15%)
  ai/dataset/plantdoc_test/<class>/   PlantDoc test photos (evaluation ONLY)

Class folder names are taken from ai/dataset/raw/tomato/train so they match
the V4 model exactly. PlantDoc images are re-saved as RGB JPEG (some PlantDoc
files are PNG/WEBP or broken); unreadable files are skipped. Exact duplicates
are removed, and any PlantDoc test photo identical to a training/validation
photo is dropped so the test stays honest.

Run from ~/projects/TomatoDoc:
  python3 ai/prepare_v5_dataset.py
"""
import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path.home() / "projects" / "TomatoDoc"
KAGGLE = ROOT / "ai/dataset/raw/tomato"
PLANTDOC = ROOT / "ai/plantdoc"
OUT = ROOT / "ai/dataset/v5"
TEST_OUT = ROOT / "ai/dataset/plantdoc_test"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".jfif"}

# PlantDoc folder name -> keywords that identify the matching Kaggle class.
PLANTDOC_MAP = {
    "Tomato leaf": ["healthy"],
    "Tomato Early blight leaf": ["early"],
    "Tomato leaf late blight": ["late"],
    "Tomato leaf bacterial spot": ["bacterial"],
    "Tomato Septoria leaf spot": ["septoria"],
    "Tomato mold leaf": ["mold"],
    "Tomato leaf mosaic virus": ["mosaic"],
    "Tomato leaf yellow virus": ["yellow"],
    "Tomato two spotted spider mites leaf": ["spider"],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def images(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTS)


def kaggle_class(keywords, classes):
    hits = [c for c in classes if all(k in c.lower() for k in keywords)]
    if len(hits) != 1:
        raise SystemExit(f"Could not match {keywords} to one class in {classes}")
    return hits[0]


def save_jpeg(src, dst):
    try:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.save(dst, "JPEG", quality=95)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3,
                    help="copies of each PlantDoc training photo (default 3)")
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    for folder in (OUT, TEST_OUT):
        if folder.exists():
            raise SystemExit(f"{folder} already exists. Delete it first:\n  rm -rf {folder}")
    if not (PLANTDOC / "train").is_dir():
        raise SystemExit(f"PlantDoc not found at {PLANTDOC}/train")

    classes = sorted(d.name for d in (KAGGLE / "train").iterdir() if d.is_dir())
    print(f"Kaggle classes ({len(classes)}): {classes}")
    mapping = {pd: kaggle_class(kw, classes) for pd, kw in PLANTDOC_MAP.items()}

    counts = Counter()
    seen = set()

    # 1. Kaggle images, copied as they are.
    for split in ("train", "val"):
        for cls in classes:
            target = OUT / split / cls
            target.mkdir(parents=True, exist_ok=True)
            for p in images(KAGGLE / split / cls):
                seen.add(sha(p))
                shutil.copy2(p, target / f"kaggle_{p.name}")
                counts[f"{split} kaggle"] += 1

    # 2. PlantDoc train -> 85% train (repeated) / 15% val.
    skipped = dupes = 0
    for pd_name, cls in mapping.items():
        folder = PLANTDOC / "train" / pd_name
        if not folder.is_dir():
            print(f"  (PlantDoc train has no folder '{pd_name}', skipped)")
            continue
        unique = []
        for p in images(folder):
            d = sha(p)
            if d in seen:
                dupes += 1
                continue
            seen.add(d)
            unique.append(p)
        rng.shuffle(unique)
        n_val = round(len(unique) * args.val_share)
        for split, paths in (("val", unique[:n_val]), ("train", unique[n_val:])):
            repeat = args.repeat if split == "train" else 1
            for n, p in enumerate(paths):
                for r in range(repeat):
                    dst = OUT / split / cls / f"plantdoc_{n:04d}_{r}.jpg"
                    if not save_jpeg(p, dst):
                        skipped += 1
                        break
                else:
                    counts[f"{split} plantdoc unique"] += 1
                    counts[f"{split} plantdoc files"] += repeat
                    counts[f"{split} plantdoc {cls}"] += 1

    # 3. PlantDoc test -> evaluation folder (never trained on).
    test_dupes = 0
    for pd_name, cls in mapping.items():
        folder = PLANTDOC / "test" / pd_name
        if not folder.is_dir():
            continue
        target = TEST_OUT / cls
        target.mkdir(parents=True, exist_ok=True)
        for n, p in enumerate(images(folder)):
            d = sha(p)
            if d in seen:
                test_dupes += 1
                continue
            seen.add(d)
            if save_jpeg(p, target / f"plantdoc_test_{n:04d}.jpg"):
                counts[f"test {cls}"] += 1
                counts["test total"] += 1
            else:
                skipped += 1
    for d in list(TEST_OUT.iterdir()):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    print("\nV5 dataset created in", OUT)
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")
    print(f"  skipped unreadable files: {skipped}")
    print(f"  PlantDoc train photos identical to another photo (dropped): {dupes}")
    print(f"  PlantDoc test photos identical to a training photo (dropped): {test_dupes}")
    print("\nPlantDoc test set for evaluation:", TEST_OUT)


if __name__ == "__main__":
    main()