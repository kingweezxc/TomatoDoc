
from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET = ROOT / "ai/dataset/raw/tomato"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


for split in ("train", "val"):
    print(f"\n--- {split.upper()} INTERNAL DUPLICATES ---")
    groups = defaultdict(list)

    for path in sorted((DATASET / split).rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            groups[get_hash(path)].append(path)

    duplicates = [
        paths for paths in groups.values()
        if len(paths) > 1
    ]

    extra_copies = sum(len(paths) - 1 for paths in duplicates)
    cross_class = [
        paths for paths in duplicates
        if len({
            path.relative_to(DATASET / split).parts[0]
            for path in paths
        }) > 1
    ]

    print("Unique image contents:", len(groups))
    print("Duplicate groups:", len(duplicates))
    print("Extra copies beyond one per group:", extra_copies)
    print("Groups spanning multiple classes:", len(cross_class))

    for paths in duplicates[:20]:
        print("\nDuplicate group:")
        for path in paths:
            print(" ", path.relative_to(DATASET))

    if len(duplicates) > 20:
        print("Additional groups not displayed:", len(duplicates) - 20)

print("\nAudit complete. No files were changed.")
