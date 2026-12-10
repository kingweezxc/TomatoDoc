"""Pick one clear example photo per disease for the app's Disease guide.
For each class folder in ai/dataset/raw/tomato/val, the V5 model scores up to
40 photos and the one it is most sure about is saved (480x480) as
frontend/img/diseases/<key>.jpg. To use your own photo, replace that file."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL = ROOT / "ai/dataset/raw/tomato/val"
OUT = ROOT / "frontend/img/diseases"
MODEL = ROOT / "ai/models/tomatodoc_mobilenetv2_v5_field_best.keras"
LABELS = ROOT / "ai/models/mobilenetv2_v5_field_class_names.json"
KEYS = [("healthy", "healthy"), ("bacterial", "bacterial_spot"), ("early", "early_blight"),
        ("late", "late_blight"), ("mold", "leaf_mold"), ("septoria", "septoria"),
        ("spider", "spider_mites"), ("target", "target_spot"), ("mosaic", "mosaic"), ("curl", "curl")]

def key_for(name):
    n = name.lower()
    return next((k for word, k in KEYS if word in n), None)

def square(path, size):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return ImageOps.fit(img, (size, size), Image.LANCZOS)

from tensorflow import keras
model = keras.models.load_model(MODEL, compile=False)
names = json.loads(LABELS.read_text())
OUT.mkdir(parents=True, exist_ok=True)
for folder in sorted(d for d in VAL.iterdir() if d.is_dir()):
    key = key_for(folder.name)
    if not key or folder.name not in names:
        print(f"skip {folder.name}")
        continue
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:40]
    batch = np.stack([np.asarray(square(p, 224), dtype="float32") for p in files])
    probs = model.predict(batch, verbose=0)[:, names.index(folder.name)]
    best = files[int(probs.argmax())]
    square(best, 480).save(OUT / f"{key}.jpg", "JPEG", quality=82)
    print(f"{key:15s} <- {best.name}  ({probs.max()*100:.1f}%)")
print("Saved to", OUT)
