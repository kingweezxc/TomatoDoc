
from pathlib import Path

ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET = ROOT / "ai/dataset/raw/tomato"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ("train", "val"):
    split_dir = DATASET / split

    print(f"\n--- {split.upper()} DATASET AUDIT ---")

    if not split_dir.is_dir():
        print("Folder not found:", split_dir)
        continue

    total = 0
    suspicious = []

    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            p for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        total += len(images)
        print(f"{class_dir.name}: {len(images)} images")

        for image in images:
            name = image.name.lower()
            if "original" in name or "augmented" in name:
                suspicious.append(image)

    print("TOTAL IMAGES:", total)
    print("Files with original/augmented in name:", len(suspicious))

    for image in suspicious[:30]:
        print("REVIEW:", image.relative_to(DATASET))

    if len(suspicious) > 30:
        print("Additional files to review:", len(suspicious) - 30)

print("\nAudit complete. No files were changed.")
