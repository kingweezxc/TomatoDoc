
from pathlib import Path

root = Path("ai/dataset/raw/tomato")
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ("train", "val"):
    folder = root / split
    print(f"\n--- {split.upper()} ---")

    if not folder.exists():
        print("Folder not found:", folder.resolve())
        continue

    total = 0

    for class_folder in sorted(folder.iterdir()):
        if not class_folder.is_dir():
            continue

        images = [
            p for p in class_folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        total += len(images)
        print(f"{class_folder.name}: {len(images)} images")

    print("TOTAL:", total)
