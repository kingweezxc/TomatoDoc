from pathlib import Path
import csv
import hashlib
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ============================================================
# TomatoDoc MobileNetV2 V5 (field photos)
# Same architecture and settings as V4, but trained on
# Kaggle images + PlantDoc real-world photos (ai/dataset/v5,
# built by prepare_v5_dataset.py) with stronger augmentation
# for lighting, colour and framing. Saves to "_v5_field" names,
# so the V4 model and reports are not overwritten.
# ============================================================

START_TIME = time.time()

SEED = 1337
keras.utils.set_random_seed(SEED)

ROOT = Path.home() / "projects" / "TomatoDoc"
TRAIN_DIR = ROOT / "ai/dataset/v5/train"
VAL_DIR = ROOT / "ai/dataset/v5/val"
MODEL_DIR = ROOT / "ai/models"
REPORT_DIR = ROOT / "ai/reports/mobilenetv2_v5_field"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 10

HEAD_EPOCHS = 15
FINE_TUNE_EPOCHS = 20
FINE_TUNE_LAYERS = 40

BEST_PATH = MODEL_DIR / "tomatodoc_mobilenetv2_v5_field_best.keras"
LABELS_PATH = MODEL_DIR / "mobilenetv2_v5_field_class_names.json"

PHASE1_BEST_PATH = REPORT_DIR / "phase1_best.keras"
PHASE2_BEST_PATH = REPORT_DIR / "phase2_best.keras"
PHASE1_LOG = REPORT_DIR / "phase1_history.csv"
PHASE2_LOG = REPORT_DIR / "phase2_history.csv"

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))


# ============================================================
# 1. Verify no exact duplicates across train and validation
# ============================================================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if not TRAIN_DIR.is_dir() or not VAL_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset folders not found.\nTrain: {TRAIN_DIR}\nVal: {VAL_DIR}"
    )

print("\nChecking for exact duplicates across train and val...")


def hashes(folder):
    return {
        image_hash(path)
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


overlap = hashes(TRAIN_DIR) & hashes(VAL_DIR)
if overlap:
    raise ValueError(
        f"Found {len(overlap)} identical image contents across "
        "train and val. Resolve these before training."
    )
print("No exact duplicate image contents found across splits.")


# ============================================================
# 2. Load datasets
# ============================================================

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED,
)

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

class_names = train_ds.class_names

if len(class_names) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, found "
        f"{len(class_names)}: {class_names}"
    )
if class_names != val_ds.class_names:
    raise ValueError("Training and validation class order do not match.")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# ============================================================
# 3. Model (V4 architecture, stronger augmentation)
# ============================================================

augmentation = keras.Sequential(
    [
        # Stronger than V4: field photos vary in light, colour and framing.
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom((-0.25, 0.15)),
        layers.RandomTranslation(height_factor=0.10, width_factor=0.10),
        layers.RandomBrightness(0.25, value_range=(0, 255)),
        layers.RandomContrast(0.30),
    ],
    name="training_augmentation",
)

base_model = keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
x = augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(
    NUM_CLASSES, activation="softmax", name="disease_predictions"
)(x)

model = keras.Model(inputs, outputs, name="TomatoDoc_MobileNetV2_V5")


def compile_model(target_model, learning_rate):
    target_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def make_callbacks(phase_best_path, log_path):
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(phase_best_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2,
            min_lr=1e-7, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.TerminateOnNaN(),
        # NEW: saves accuracy and loss for every epoch.
        keras.callbacks.CSVLogger(str(log_path)),
    ]


device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
print("Training device:", device)


# ============================================================
# 4. Phase 1: train the classification head
# ============================================================

print("\n" + "=" * 60 + "\nPHASE 1: TRAIN CLASSIFICATION HEAD\n" + "=" * 60)
phase1_start = time.time()

compile_model(model, 3e-4)
with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=make_callbacks(PHASE1_BEST_PATH, PHASE1_LOG),
    )

phase1_minutes = (time.time() - phase1_start) / 60
phase1_model = keras.models.load_model(PHASE1_BEST_PATH)
phase1_loss, phase1_accuracy = phase1_model.evaluate(val_ds, verbose=0)


# ============================================================
# 5. Phase 2: fine-tune from the best Phase 1 checkpoint
# ============================================================

print("\n" + "=" * 60 + "\nPHASE 2: FINE-TUNE MOBILENETV2\n" + "=" * 60)
phase2_start = time.time()

model = keras.models.load_model(PHASE1_BEST_PATH)
base_model = model.get_layer("mobilenetv2_1.00_224")
base_model.trainable = True

for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

compile_model(model, 1e-5)
with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=make_callbacks(PHASE2_BEST_PATH, PHASE2_LOG),
    )

phase2_minutes = (time.time() - phase2_start) / 60
phase2_model = keras.models.load_model(PHASE2_BEST_PATH)
phase2_loss, phase2_accuracy = phase2_model.evaluate(val_ds, verbose=0)


# ============================================================
# 6. Select the best checkpoint across both phases
# ============================================================

if phase1_loss <= phase2_loss:
    best_model, selected_phase = phase1_model, "Phase 1"
else:
    best_model, selected_phase = phase2_model, "Phase 2"

best_model.save(BEST_PATH)
LABELS_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")


# ============================================================
# 7. Training curves (both phases on one timeline)
# ============================================================

def read_log(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


log1, log2 = read_log(PHASE1_LOG), read_log(PHASE2_LOG)
rows = log1 + log2
epochs = list(range(1, len(rows) + 1))


def column(name):
    return [float(row[name]) for row in rows]


def best_epoch(log):
    losses = [float(row["val_loss"]) for row in log]
    return int(np.argmin(losses)) + 1


for metric, title, filename in (
    ("accuracy", "Training and Validation Accuracy", "training_accuracy.png"),
    ("loss", "Training and Validation Loss", "training_loss.png"),
):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(epochs, column(metric), marker="o", markersize=3,
            label=f"Training {metric}")
    ax.plot(epochs, column(f"val_{metric}"), marker="o", markersize=3,
            label=f"Validation {metric}")
    ax.axvline(len(log1) + 0.5, color="gray", linestyle="--", linewidth=1)
    ax.text(len(log1) + 0.7, ax.get_ylim()[1], "Fine-tuning starts",
            va="top", fontsize=9, color="gray")
    ax.set_title(f"TomatoDoc MobileNetV2 V5: {title}")
    ax.set_xlabel("Epoch (Phase 1 followed by Phase 2)")
    ax.set_ylabel(metric.capitalize())
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / filename, dpi=160)
    plt.close(fig)


# ============================================================
# 8. Evaluation reports
# ============================================================

loss, accuracy = best_model.evaluate(val_ds, verbose=1)
probabilities = best_model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)
y_true = np.concatenate([labels.numpy() for _, labels in val_ds])

report = classification_report(
    y_true, y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)
(REPORT_DIR / "classification_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)

matrix = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
fig, ax = plt.subplots(figsize=(15, 13))
ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=[
        name.replace("Tomato___", "").replace("_", " ")
        for name in class_names
    ],
).plot(ax=ax, xticks_rotation=90, cmap="viridis", colorbar=False)
ax.set_title("TomatoDoc MobileNetV2 V5 Confusion Matrix")
fig.tight_layout()
fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 9. Run summary (paste this output to Claude)
# ============================================================

total_minutes = (time.time() - START_TIME) / 60
selected_log = log1 if selected_phase == "Phase 1" else log2
selected_epoch = best_epoch(selected_log)
selected_row = selected_log[selected_epoch - 1]

summary = {
    "training_images": int(sum(1 for _ in TRAIN_DIR.rglob("*")
                               if _.suffix.lower() in IMAGE_EXTENSIONS)),
    "validation_images": int(len(y_true)),
    "phase1_epochs_run": len(log1),
    "phase1_best_epoch": best_epoch(log1),
    "phase1_best_val_loss": round(float(phase1_loss), 4),
    "phase1_best_val_accuracy": round(float(phase1_accuracy) * 100, 2),
    "phase1_minutes": round(phase1_minutes, 1),
    "phase2_epochs_run": len(log2),
    "phase2_best_epoch": best_epoch(log2),
    "phase2_best_val_loss": round(float(phase2_loss), 4),
    "phase2_best_val_accuracy": round(float(phase2_accuracy) * 100, 2),
    "phase2_minutes": round(phase2_minutes, 1),
    "selected_phase": selected_phase,
    "selected_epoch_within_phase": selected_epoch,
    "selected_train_accuracy": round(float(selected_row["accuracy"]) * 100, 2),
    "selected_train_loss": round(float(selected_row["loss"]), 4),
    "final_val_accuracy": round(float(accuracy) * 100, 2),
    "final_val_loss": round(float(loss), 4),
    "macro_f1": round(report["macro avg"]["f1-score"] * 100, 2),
    "correct": int((y_true == y_pred).sum()),
    "total_minutes": round(total_minutes, 1),
    "model_file_mb": round(BEST_PATH.stat().st_size / 1024 / 1024, 1),
}
(REPORT_DIR / "run_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print("\nPER-CLASS CLASSIFICATION REPORT")
print(classification_report(
    y_true, y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    digits=4,
    zero_division=0,
))

print("\n" + "=" * 60 + "\nRUN SUMMARY (copy everything below)\n" + "=" * 60)
for key, value in summary.items():
    print(f"{key}: {value}")
print("\nSaved in:", REPORT_DIR)
print("  training_accuracy.png, training_loss.png, confusion_matrix.png,")
print("  phase1_history.csv, phase2_history.csv, run_summary.json")