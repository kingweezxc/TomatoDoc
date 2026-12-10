
from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path("ai/dataset/raw/tomato")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def collect(split):
    results = defaultdict(list)
    folder = ROOT / split

    for class_dir in folder.iterdir():
        if not class_dir.is_dir():
            continue

        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                results[sha256(path)].append(
                    (class_dir.name, str(path))
                )

    return results

print("Checking training images...")
train = collect("train")

print("Checking validation images...")
val = collect("val")

overlap = set(train) & set(val)

print(f"\nUnique image files in train: {sum(map(len, train.values()))}")
print(f"Unique image files in val:   {sum(map(len, val.values()))}")
print(f"Identical images across splits: {len(overlap)}")

for digest in list(overlap)[:20]:
    print("\nMatching image:")
    print("TRAIN:", train[digest][0])
    print("VAL:  ", val[digest][0])

if not overlap:
    print("\nNo exact duplicate files found across train and val.")
else:
    print("\nReview these overlaps before training V3.")
