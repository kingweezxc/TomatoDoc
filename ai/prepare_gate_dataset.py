"""
Build the dataset for the TomatoDoc "is this a tomato leaf?" gate model.

Creates (by copying, never moving or deleting anything):
  ai/dataset/gate/train/tomato_leaf/
  ai/dataset/gate/train/not_tomato_leaf/
  ai/dataset/gate/val/tomato_leaf/
  ai/dataset/gate/val/not_tomato_leaf/

tomato_leaf      = a sample of your existing tomato train/val images
not_tomato_leaf  = every image in the folder(s) you pass with --negatives
                   (other plant leaves, weeds, soil, hands, animals,
                   objects...), split 85% train / 15% val

Usage (from the TomatoDoc project folder, .venv active):
  python3 ai/prepare_gate_dataset.py --negatives ~/gate_negatives
"""

from pathlib import Path
import argparse
import hashlib
import random
import shutil

ROOT = Path.home() / "projects" / "TomatoDoc"
TOMATO_DIR = ROOT / "ai/dataset/raw/tomato"
OUT_DIR = ROOT / "ai/dataset/gate"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images_in(folder):
    return sorted(
        p for p in Path(folder).expanduser().rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--negatives", nargs="+", required=True,
                        help="Folder(s) of images that are NOT tomato leaves")
    parser.add_argument("--extra-tomato", nargs="*", default=[],
                        help="Folder(s) of YOUR OWN tomato leaf photos "
                             "(field photos with real backgrounds). All of "
                             "them are used, split 85%% train / 15%% val.")
    parser.add_argument("--extra-repeat", type=int, default=5,
                        help="copy each field photo this many times into train "
                             "so a few dozen photos are not drowned out")
    parser.add_argument("--tomato-train-per-class", type=int, default=300)
    parser.add_argument("--tomato-val-per-class", type=int, default=50)
    parser.add_argument("--val-share", type=float, default=0.15)
    parser.add_argument("--max-negatives", type=int, default=4000,
                        help="Randomly sample at most this many negatives, "
                             "spread evenly across the negative subfolders")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if OUT_DIR.exists() and any(OUT_DIR.rglob("*")):
        raise SystemExit(
            f"{OUT_DIR} is not empty. Rename or remove it first so old "
            "and new gate data do not mix."
        )

    rng = random.Random(args.seed)

    # 0. Check the negatives exist BEFORE copying anything.
    for folder in args.negatives:
        if not Path(folder).expanduser().is_dir():
            raise SystemExit(f"Negatives folder not found: {folder}")
    found = sum(len(images_in(folder)) for folder in args.negatives)
    print(f"Found {found} candidate negative images.")
    if found < 200:
        raise SystemExit(
            f"Only {found} negative images found. Collect more "
            "(aim for at least 2,000) before training. Nothing was copied."
        )

    for folder in args.extra_tomato:
        if not Path(folder).expanduser().is_dir():
            raise SystemExit(f"Extra tomato folder not found: {folder}")

    # 1. Hash every tomato image so tomato photos can't slip into negatives.
    tomato_hashes = {
        sha256(path)
        for split in ("train", "val")
        for path in images_in(TOMATO_DIR / split)
    }
    extra_tomato, extra_seen = [], set()
    for folder in args.extra_tomato:
        for path in images_in(folder):
            digest = sha256(path)
            if digest not in extra_seen:
                extra_seen.add(digest)
                extra_tomato.append(path)
    tomato_hashes |= extra_seen
    if args.extra_tomato:
        print(f"Found {len(extra_tomato)} of your own tomato photos.")

    # 2. Negatives: remove exact duplicates and any tomato images by mistake.
    negatives, seen, skipped_tomato = [], set(), 0
    for folder in args.negatives:
        for path in images_in(folder):
            digest = sha256(path)
            if digest in tomato_hashes:
                skipped_tomato += 1
                continue
            if digest in seen:
                continue
            seen.add(digest)
            negatives.append(path)

    if len(negatives) < 200:
        raise SystemExit(
            f"Only {len(negatives)} negative images found. Collect more "
            "(aim for at least 2,000) before training."
        )

    # 2b. Cap the number of negatives, taking an even share from each
    #     subfolder (e.g. each PlantVillage crop/disease folder) so no
    #     single crop dominates.
    if len(negatives) > args.max_negatives:
        groups = {}
        for path in negatives:
            groups.setdefault(path.parent, []).append(path)
        for paths in groups.values():
            rng.shuffle(paths)
        sampled, round_index = [], 0
        while len(sampled) < args.max_negatives:
            added = False
            for paths in groups.values():
                if round_index < len(paths) and len(sampled) < args.max_negatives:
                    sampled.append(paths[round_index])
                    added = True
            if not added:
                break
            round_index += 1
        print(f"Sampled {len(sampled)} of {len(negatives)} negatives "
              f"from {len(groups)} folders.")
        negatives = sampled

    # 3. Tomato leaves: sample from each disease class, keep train/val apart.
    counts = {}
    for split, per_class in (("train", args.tomato_train_per_class),
                             ("val", args.tomato_val_per_class)):
        target = OUT_DIR / split / "tomato_leaf"
        target.mkdir(parents=True, exist_ok=True)
        total = 0
        for class_dir in sorted((TOMATO_DIR / split).iterdir()):
            if not class_dir.is_dir():
                continue
            files = images_in(class_dir)
            for path in rng.sample(files, min(per_class, len(files))):
                shutil.copy2(path, target / f"{class_dir.name}__{path.name}")
                total += 1
        counts[f"{split}/tomato_leaf"] = total

    # 3b. Your own field photos of tomato leaves: all used, split 85/15.
    if extra_tomato:
        rng.shuffle(extra_tomato)
        n_extra_val = round(len(extra_tomato) * args.val_share)
        for split, paths in (("val", extra_tomato[:n_extra_val]),
                             ("train", extra_tomato[n_extra_val:])):
            target = OUT_DIR / split / "tomato_leaf"
            repeat = max(1, args.extra_repeat) if split == "train" else 1
            for number, path in enumerate(paths):
                for copy in range(repeat):
                    shutil.copy2(path, target / f"field_{number:05d}_{copy}{path.suffix.lower()}")
            counts[f"{split}/tomato_leaf"] += len(paths) * repeat
            counts[f"{split}/tomato_leaf (field photos x{repeat})"] = len(paths) * repeat

    # 4. Split negatives 85/15 and copy them.
    rng.shuffle(negatives)
    n_val = round(len(negatives) * args.val_share)
    splits = {"val": negatives[:n_val], "train": negatives[n_val:]}

    for split, paths in splits.items():
        target = OUT_DIR / split / "not_tomato_leaf"
        target.mkdir(parents=True, exist_ok=True)
        for number, path in enumerate(paths):
            shutil.copy2(path, target / f"neg_{number:06d}{path.suffix.lower()}")
        counts[f"{split}/not_tomato_leaf"] = len(paths)

    print("\nGate dataset created in", OUT_DIR)
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")
    if skipped_tomato:
        print(f"  (skipped {skipped_tomato} negatives identical to tomato images)")


if __name__ == "__main__":
    main()