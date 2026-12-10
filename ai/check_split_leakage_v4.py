
from pathlib import Path
import hashlib
from collections import defaultdict

ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET = ROOT / "ai/dataset/raw/tomato"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def collect_images(split):
    split_dir = DATASET / split
    hashes = defaultdict(list)

    for path in split_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            hashes[sha256_file(path)].append(path)

    return hashes


print("Scanning training images...")
train_hashes = collect_images("train")

print("Scanning validation images...")
val_hashes = collect_images("val")

overlap = set(train_hashes) & set(val_hashes)

print("\n--- V4 EXACT DUPLICATE AUDIT ---")
print("Unique image contents in train:", len(train_hashes))
print("Unique image contents in val:", len(val_hashes))
print("Matching content groups across splits:", len(overlap))

for digest in sorted(overlap):
    print("\nMatching image content:")

    for path in train_hashes[digest]:
        print("TRAIN:", path.relative_to(DATASET))

    for path in val_hashes[digest]:
        print("VAL:  ", path.relative_to(DATASET))

if overlap:
    print("\nWARNING: Review matching files before training.")
else:
    print("\nNo exact content duplicates found across splits.")

print("Audit complete. No files were changed.")
