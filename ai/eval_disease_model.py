"""Evaluate a disease model on a folder of labelled images (<folder>/<class>/*.jpg).

Folders may contain only some classes (PlantDoc has no Target Spot); the
report covers the classes present. Images are resized exactly like app.py.

Examples (run from ~/projects/TomatoDoc):
  python3 ai/eval_disease_model.py ai/dataset/plantdoc_test            # V4 (default)
  python3 ai/eval_disease_model.py ai/dataset/plantdoc_test --model v5
  python3 ai/eval_disease_model.py ai/gate_test/field_tomato --model v5 --unlabelled
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
MODELS = {
    "v4": ("tomatodoc_mobilenetv2_tuned_v4_logged_best.keras",
           "mobilenetv2_tuned_v4_logged_class_names.json"),
    "v5": ("tomatodoc_mobilenetv2_v5_field_best.keras",
           "mobilenetv2_v5_field_class_names.json"),
}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img.resize((224, 224), Image.BILINEAR), dtype="float32")


def short(name):
    return name.replace("Tomato___", "").replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="v4", choices=MODELS)
    ap.add_argument("--unlabelled", action="store_true",
                    help="folder has no class subfolders; just count predictions")
    args = ap.parse_args()

    model_file, labels_file = MODELS[args.model]
    model = keras.models.load_model(ROOT / "ai/models" / model_file)
    names = json.loads((ROOT / "ai/models" / labels_file).read_text())
    folder = Path(args.folder)

    if args.unlabelled:
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
        preds = []
        for p in files:
            prob = model.predict(load(p)[None], verbose=0)[0]
            preds.append(short(names[int(prob.argmax())]))
        print(f"\n{args.model.upper()} predictions on {len(files)} photos in {folder}:")
        for name, n in Counter(preds).most_common():
            print(f"  {name}: {n}")
        return

    y_true, y_pred = [], []
    for class_dir in sorted(d for d in folder.iterdir() if d.is_dir()):
        if class_dir.name not in names:
            print(f"  (skipping folder '{class_dir.name}': not a model class)")
            continue
        label = names.index(class_dir.name)
        files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in EXTS)
        for start in range(0, len(files), 32):
            batch = np.stack([load(p) for p in files[start:start + 32]])
            y_pred += list(model.predict(batch, verbose=0).argmax(axis=1))
            y_true += [label] * len(batch)

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    present = sorted(set(y_true))
    print(f"\n{args.model.upper()} on {folder}: {len(y_true)} images")
    print(f"Accuracy: {(y_true == y_pred).mean() * 100:.2f}% "
          f"({(y_true == y_pred).sum()}/{len(y_true)})")
    f1s = []
    print(f"\n{'class':32s} {'n':>4s} {'precision':>9s} {'recall':>7s} {'f1':>7s}")
    for c in present:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        n = int((y_true == c).sum())
        npred = int((y_pred == c).sum())
        prec = tp / npred if npred else 0.0
        rec = tp / n
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print(f"{short(names[c]):32s} {n:4d} {prec*100:8.2f}% {rec*100:6.2f}% {f1*100:6.2f}%")
    print(f"\nMacro F1 (classes present): {np.mean(f1s) * 100:.2f}%")
    print("Most common predictions:",
          {short(names[k]): v for k, v in Counter(y_pred.tolist()).most_common(4)})


if __name__ == "__main__":
    main()