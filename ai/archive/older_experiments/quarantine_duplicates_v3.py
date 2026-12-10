
from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

ROOT = Path("ai/dataset/raw/tomato")
TRAIN = ROOT / "train"
VAL = ROOT / "val"
QUARANTINE = ROOT / "val_duplicates_quarantine"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

train_hashes = set()

for path in TRAIN.rglob("*"):
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        train_hashes.add(digest(path))

duplicates = []

for path in VAL.rglob("*"):
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        if digest(path) in train_hashes:
            duplicates.append(path)

print(f"Exact duplicate validation images: {len(duplicates)}")
print("Preview (first 20):")
for path in duplicates[:20]:
    print(path)

confirm = input(
    "\nMove these files out of val into quarantine? Type MOVE to continue: "
)

if confirm != "MOVE":
    print("Cancelled. No files were moved.")
    raise SystemExit

for path in duplicates:
    destination = QUARANTINE / path.relative_to(VAL)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(destination))

print(f"\nMoved {len(duplicates)} files to {QUARANTINE}")
print("No training images were changed.")
