
from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import shutil

ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET = ROOT / "ai/dataset/raw/tomato"

# Start with validation only.
SPLIT = "train"

QUARANTINE = DATASET / f"{SPLIT}_internal_duplicates_quarantine"
MANIFEST = ROOT / "ai/reports/v4_training_duplicate_manifest.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

split_dir = DATASET / SPLIT
groups = defaultdict(list)

for path in sorted(split_dir.rglob("*")):
    if (
        path.is_file()
        and path.suffix.lower() in EXTENSIONS
        and QUARANTINE not in path.parents
    ):
        groups[sha256(path)].append(path)

duplicates = [paths for paths in groups.values() if len(paths) > 1]

# Refuse to proceed if identical contents have different class labels.
for paths in duplicates:
    classes = {
        path.relative_to(split_dir).parts[0]
        for path in paths
    }
    if len(classes) != 1:
        raise RuntimeError(
            "Duplicate group crosses class labels. "
            f"Review manually: {paths}"
        )

extra_count = sum(len(paths) - 1 for paths in duplicates)

print("Split:", SPLIT)
print("Duplicate groups:", len(duplicates))
print("Extra copies to quarantine:", extra_count)
print("Quarantine:", QUARANTINE)
print("Manifest:", MANIFEST)

if extra_count == 0:
    print("No duplicates to move.")
    raise SystemExit

confirmation = input(
    "\nType QUARANTINE to move only extra exact copies: "
)

if confirmation != "QUARANTINE":
    print("Cancelled. No files were moved.")
    raise SystemExit

if QUARANTINE.exists() and any(QUARANTINE.iterdir()):
    raise RuntimeError(
        "Quarantine folder is not empty. Stop and review it first."
    )

QUARANTINE.mkdir(parents=True, exist_ok=True)
MANIFEST.parent.mkdir(parents=True, exist_ok=True)

records = []

for paths in duplicates:
    keep = paths[0]

    for source in paths[1:]:
        relative = source.relative_to(split_dir)
        destination = QUARANTINE / relative

        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists():
            raise FileExistsError(destination)

        shutil.move(str(source), str(destination))

        records.append({
            "kept_file": str(keep.relative_to(DATASET)),
            "quarantined_file": str(destination.relative_to(DATASET)),
            "sha256": sha256(destination),
        })

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "kept_file",
            "quarantined_file",
            "sha256",
        ],
    )
    writer.writeheader()
    writer.writerows(records)

print(f"\nQuarantined {len(records)} extra files.")
print("Manifest saved:", MANIFEST)
print("Original backup remains untouched.")
