
from pathlib import Path
from collections import defaultdict
import re

ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET = ROOT / "ai/dataset/raw/tomato"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def source_key(path):
    # Identify generated filenames that contain an original filename.
    name = path.stem
    match = re.search(r"original_(.+)", name, flags=re.IGNORECASE)

    if match:
        name = match.group(1)

    # Remove a UUID suffix often added by augmentation tools.
    name = re.sub(
        r"_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{4}-[0-9a-f]{12}$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    return name.lower()

train_keys = defaultdict(list)
val_keys = defaultdict(list)

for split, results in (
    ("train", train_keys),
    ("val", val_keys),
):
    folder = DATASET / split

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            results[source_key(path)].append(path)

overlap = set(train_keys) & set(val_keys)

print("Potential shared source-name groups:", len(overlap))

for key in sorted(overlap)[:50]:
    print(f"\nPossible overlap: {key}")
    for path in train_keys[key][:3]:
        print("  TRAIN:", path.relative_to(DATASET))
    for path in val_keys[key][:3]:
        print("  VAL:  ", path.relative_to(DATASET))

print("\nFinished. No files were changed.")
