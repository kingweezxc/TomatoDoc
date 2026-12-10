"""
Builds the "Not_tomato_leaf" class for TomatoDoc.

It copies images from several source folders into:
    ai/dataset/raw/tomato/train/Not_tomato_leaf
    ai/dataset/raw/tomato/val/Not_tomato_leaf
Images are split 85% / 15% BEFORE copying, so no image appears in both train and val.

Run it from the WSL terminal:   python build_not_tomato.py
It is safe to run again: it rebuilds only the Not_tomato_leaf folders.
"""
import os
import random
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("TOMATODOC_HOME", Path.home() / "projects" / "TomatoDoc"))
DATASET = ROOT / "ai" / "dataset" / "raw" / "tomato"
CLASS_NAME = "Not_tomato_leaf"
TRAIN_OUT = DATASET / "train" / CLASS_NAME
VAL_OUT = DATASET / "val" / CLASS_NAME

DATA = Path.home() / "datasets"          # where you download the extra photo sets
SEED = 1337
VAL_FRACTION = 0.15
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# (label, folder, maximum number of images to use)
SOURCES = [
    ("pv_other_crops", ROOT / "ai" / "dataset" / "raw" / "plantvillage dataset", 500),
    ("flowers",        DATA / "flower_photos",                                    400),
    ("general",        DATA / "imagenette2-160",                                  500),
    ("mine",           DATA / "my_not_tomato",                                    400),
]


def all_images(folder):
    return [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT]


def plantvillage_images(folder):
    """Other crops (not tomato) and the 'background' class from the PlantVillage folder."""
    def ok(f):
        name = f.parent.name.lower()
        if name.startswith("tomato"):
            return False
        return "___" in name or name.startswith("background")

    imgs = [f for f in all_images(folder) if ok(f)]
    color_only = [f for f in imgs if any(p.lower() == "color" for p in f.parts)]
    return color_only or imgs


def main():
    rng = random.Random(SEED)
    for out in (TRAIN_OUT, VAL_OUT):
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)

    total_train = total_val = 0
    for label, folder, limit in SOURCES:
        if not folder.is_dir():
            print(f"[skip] {label}: folder not found -> {folder}")
            continue
        imgs = plantvillage_images(folder) if label == "pv_other_crops" else all_images(folder)
        if not imgs:
            print(f"[skip] {label}: no images found in {folder}")
            continue
        rng.shuffle(imgs)
        imgs = imgs[:limit]
        n_val = max(1, int(len(imgs) * VAL_FRACTION)) if len(imgs) > 1 else 0
        val_imgs, train_imgs = imgs[:n_val], imgs[n_val:]
        for i, src in enumerate(train_imgs):
            shutil.copy2(src, TRAIN_OUT / f"{label}_{i:05d}{src.suffix.lower()}")
        for i, src in enumerate(val_imgs):
            shutil.copy2(src, VAL_OUT / f"{label}_{i:05d}{src.suffix.lower()}")
        total_train += len(train_imgs)
        total_val += len(val_imgs)
        print(f"[ok]   {label}: {len(train_imgs)} train, {len(val_imgs)} val")

    print(f"\nNot_tomato_leaf now has {total_train} train and {total_val} val images.")
    if total_train < 800:
        print("Tip: this is on the low side. Add more of your own photos to ~/datasets/my_not_tomato and run again.")


if __name__ == "__main__":
    main()
