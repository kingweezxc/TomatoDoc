"""
Train the TomatoDoc gate model: "is this photo a tomato leaf?" (yes/no).

Same MobileNetV2 transfer-learning recipe as the disease model V4,
with one sigmoid output. Run prepare_gate_dataset.py first.

Usage (from the TomatoDoc project folder, .venv active):
  python3 ai/train_tomato_gate.py
"""

from pathlib import Path
import csv
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

START = time.time()
SEED = 1337
keras.utils.set_random_seed(SEED)

ROOT = Path.home() / "projects" / "TomatoDoc"
GATE_DIR = ROOT / "ai/dataset/gate"
MODEL_DIR = ROOT / "ai/models"
REPORT_DIR = ROOT / "ai/reports/leaf_gate"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LAYERS = 40

# Label 0 = not tomato leaf, label 1 = tomato leaf.
CLASS_NAMES = ["not_tomato_leaf", "tomato_leaf"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BEST_PATH = MODEL_DIR / "tomatodoc_leaf_gate_best.keras"
PHASE1_PATH = REPORT_DIR / "phase1_best.keras"
PHASE2_PATH = REPORT_DIR / "phase2_best.keras"
PHASE1_LOG = REPORT_DIR / "phase1_history.csv"
PHASE2_LOG = REPORT_DIR / "phase2_history.csv"


def count(folder):
    return sum(1 for p in folder.rglob("*")
               if p.is_file() and p.suffix.lower() in EXTENSIONS)


def load(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        GATE_DIR / split,
        class_names=CLASS_NAMES,
        label_mode="binary",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )


train_counts = {c: count(GATE_DIR / "train" / c) for c in CLASS_NAMES}
val_counts = {c: count(GATE_DIR / "val" / c) for c in CLASS_NAMES}
print("Train:", train_counts, "Val:", val_counts)

train_ds = load("train", True).prefetch(tf.data.AUTOTUNE)
val_ds = load("val", False).prefetch(tf.data.AUTOTUNE)

# Balance the two classes if their sizes differ.
total = sum(train_counts.values())
class_weight = {
    i: total / (2 * train_counts[name]) for i, name in enumerate(CLASS_NAMES)
}
print("Class weights:", class_weight)

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomTranslation(0.06, 0.06),
    layers.RandomContrast(0.10),
], name="training_augmentation")

base = keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="photo")
x = augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid", name="tomato_leaf_probability")(x)
model = keras.Model(inputs, outputs, name="TomatoDoc_Leaf_Gate")


def compile_model(m, lr):
    m.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )


def callbacks(best_path, log_path):
    return [
        keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss",
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2,
                                          patience=2, min_lr=1e-7, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(str(log_path)),
    ]


print("\nPHASE 1: train head")
compile_model(model, 3e-4)
model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
          class_weight=class_weight, callbacks=callbacks(PHASE1_PATH, PHASE1_LOG))
phase1 = keras.models.load_model(PHASE1_PATH)
p1_loss = phase1.evaluate(val_ds, verbose=0)[0]

print("\nPHASE 2: fine-tune")
model = keras.models.load_model(PHASE1_PATH)
base = model.get_layer("mobilenetv2_1.00_224")
base.trainable = True
for layer in base.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
compile_model(model, 1e-5)
model.fit(train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS,
          class_weight=class_weight, callbacks=callbacks(PHASE2_PATH, PHASE2_LOG))
phase2 = keras.models.load_model(PHASE2_PATH)
p2_loss = phase2.evaluate(val_ds, verbose=0)[0]

best, selected = (phase1, "Phase 1") if p1_loss <= p2_loss else (phase2, "Phase 2")
best.save(BEST_PATH)

# ---- Evaluation ----
probs = best.predict(val_ds, verbose=0).ravel()
y_true = np.concatenate([y.numpy().ravel() for _, y in val_ds]).astype(int)
y_pred = (probs >= 0.5).astype(int)

report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                               digits=4, zero_division=0)
matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

# Threshold table: how many real tomato leaves are kept and how many
# non-tomato photos are rejected at stricter thresholds.
rows = []
for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    tomato_kept = float((probs[y_true == 1] >= threshold).mean())
    others_rejected = float((probs[y_true == 0] < threshold).mean())
    rows.append((threshold, tomato_kept, others_rejected))

# ---- Curves ----
def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

log = read(PHASE1_LOG) + read(PHASE2_LOG)
epochs = range(1, len(log) + 1)
for metric in ("accuracy", "loss"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [float(r[metric]) for r in log], label=f"Training {metric}")
    ax.plot(epochs, [float(r[f"val_{metric}"]) for r in log], label=f"Validation {metric}")
    ax.axvline(len(read(PHASE1_LOG)) + 0.5, color="gray", linestyle="--")
    ax.set_title(f"TomatoDoc Leaf Gate: {metric}")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"gate_{metric}.png", dpi=160)
    plt.close(fig)

summary = {
    "train_counts": train_counts,
    "val_counts": val_counts,
    "selected_phase": selected,
    "val_accuracy_at_0.5": round(float((y_pred == y_true).mean()) * 100, 2),
    "confusion_matrix_[[not_as_not, not_as_tomato],[tomato_as_not, tomato_as_tomato]]":
        matrix.tolist(),
    "threshold_table": [
        {"threshold": t, "tomato_leaves_kept_%": round(k * 100, 2),
         "non_tomato_rejected_%": round(r * 100, 2)} for t, k, r in rows
    ],
    "training_minutes": round((time.time() - START) / 60, 1),
    "model_file_mb": round(BEST_PATH.stat().st_size / 1024 / 1024, 1),
}
(REPORT_DIR / "gate_summary.json").write_text(json.dumps(summary, indent=2),
                                              encoding="utf-8")

print("\nCLASSIFICATION REPORT (threshold 0.5)")
print(report)
print("Confusion matrix [[not->not, not->tomato], [tomato->not, tomato->tomato]]:")
print(matrix)
print("\nTHRESHOLD TABLE (pick the threshold for leaf_gate.py)")
print("threshold | tomato leaves kept | non-tomato rejected")
for t, k, r in rows:
    print(f"   {t:.2f}   |      {k:7.2%}       |      {r:7.2%}")
print("\nSaved:", BEST_PATH)
print("Reports:", REPORT_DIR)