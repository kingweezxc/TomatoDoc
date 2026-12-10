"""Split field photos: ~70% -> ai/field_photos/tomato (gate training),
~30% -> ai/gate_test/field_tomato (testing only). Photos taken within
2 minutes of each other stay together. Files are copied, not moved."""
from datetime import datetime
from pathlib import Path
import random, shutil, sys
from PIL import Image

ROOT = Path.home() / "projects" / "TomatoDoc"
TRAIN_DIR = ROOT / "ai" / "field_photos" / "tomato"
TEST_DIR = ROOT / "ai" / "gate_test" / "field_tomato"
TEST_SHARE, GAP_SECONDS, SEED = 0.30, -1, 1337
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def taken_at(path):
    try:
        exif = Image.open(path).getexif()
        value = exif.get(36867) or exif.get(306) or exif.get_ifd(0x8769).get(36867)
        if value:
            return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime)

source = Path(sys.argv[1]).expanduser()
photos = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
if not photos:
    sys.exit(f"No photos found in {source}")
for folder in (TRAIN_DIR, TEST_DIR):
    if folder.exists() and any(folder.iterdir()):
        sys.exit(f"{folder} is not empty. Move its files away first.")
    folder.mkdir(parents=True, exist_ok=True)

timed = sorted((taken_at(p), p) for p in photos)
groups, current, last = [], [], None
for when, path in timed:
    if last is not None and (when - last).total_seconds() > GAP_SECONDS:
        groups.append(current); current = []
    current.append(path); last = when
groups.append(current)

random.Random(SEED).shuffle(groups)
target = round(len(photos) * TEST_SHARE)
test, train = [], []
for group in groups:
    (test if len(test) < target else train).extend(group)
for paths, folder in ((train, TRAIN_DIR), (test, TEST_DIR)):
    for n, path in enumerate(paths):
        shutil.copy2(path, folder / f"field_{n:04d}{path.suffix.lower()}")

print(f"Photos: {len(photos)} in {len(groups)} groups (taken within {GAP_SECONDS}s = same group)")
print(f"  Training (gate model): {len(train)} -> {TRAIN_DIR}")
print(f"  Testing only:          {len(test)} -> {TEST_DIR}")
if len(groups) < 10:
    print("Warning: very few groups; photos from more plants would make the test more trustworthy.")
