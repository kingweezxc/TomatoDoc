
from pathlib import Path
import hashlib
import json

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
# TomatoDoc MobileNetV2 V4
# Uses the cleaned dataset and preserves previous experiments.
# ============================================================

SEED = 1337
keras.utils.set_random_seed(SEED)

ROOT = Path.home() / "projects" / "TomatoDoc"
TRAIN_DIR = ROOT / "ai/dataset/raw/tomato/train"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"
MODEL_DIR = ROOT / "ai/models"
REPORT_DIR = ROOT / "ai/reports/mobilenetv2_tuned_v4"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 10

HEAD_EPOCHS = 15
FINE_TUNE_EPOCHS = 20
FINE_TUNE_LAYERS = 40

BEST_PATH = MODEL_DIR / "tomatodoc_mobilenetv2_tuned_v4_best.keras"
FINAL_PATH = MODEL_DIR / "tomatodoc_mobilenetv2_tuned_v4_final.keras"
LABELS_PATH = MODEL_DIR / "mobilenetv2_tuned_v4_class_names.json"

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))


# ============================================================
# 1. Verify exact duplicates across train and validation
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

train_hashes = {
    image_hash(path)
    for path in TRAIN_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
}

val_hashes = {
    image_hash(path)
    for path in VAL_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
}

overlap = train_hashes & val_hashes

if overlap:
    raise ValueError(
        f"Found {len(overlap)} identical image contents across "
        "train and val. Resolve these before training."
    )

print("No exact duplicate image contents found across splits.")


# ============================================================
# 2. Load datasets and verify class order
# ============================================================

print("\nLoading training dataset...")

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED,
)

print("\nLoading validation dataset...")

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
    raise ValueError(
        "Training and validation class names or order do not match."
    )

print("\nClasses:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")


# ============================================================
# 3. Data augmentation
# ============================================================

augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(
            height_factor=0.06,
            width_factor=0.06,
        ),
        layers.RandomContrast(0.10),
    ],
    name="training_augmentation",
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# ============================================================
# 4. Build MobileNetV2
# ============================================================

base_model = keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")

x = augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)

# Keep pretrained Batch Normalization statistics stable.
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.25)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="disease_predictions",
)(x)

model = keras.Model(inputs, outputs, name="TomatoDoc_MobileNetV2_V4")


# ============================================================
# 5. Training helpers and checkpoint management
# ============================================================

def compile_model(learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def make_callbacks(phase_best_path):
    return [
        # Each phase gets its own best-epoch checkpoint.
        keras.callbacks.ModelCheckpoint(
            filepath=str(phase_best_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.TerminateOnNaN(),
    ]


PHASE1_BEST_PATH = REPORT_DIR / "phase1_best.keras"
PHASE2_BEST_PATH = REPORT_DIR / "phase2_best.keras"

device = (
    "/GPU:0"
    if tf.config.list_physical_devices("GPU")
    else "/CPU:0"
)

print("Training device:", device)


# ============================================================
# 6. Phase 1: Train the classification head
# ============================================================

print("\n" + "=" * 60)
print("PHASE 1: TRAIN CLASSIFICATION HEAD")
print("=" * 60)

base_model.trainable = False
compile_model(learning_rate=3e-4)

with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=make_callbacks(PHASE1_BEST_PATH),
    )

if not PHASE1_BEST_PATH.exists():
    raise FileNotFoundError("Phase 1 checkpoint was not created.")

phase1_model = keras.models.load_model(PHASE1_BEST_PATH)
phase1_loss, phase1_accuracy = phase1_model.evaluate(
    val_ds, verbose=0
)

print(f"Phase 1 best validation loss: {phase1_loss:.4f}")
print(f"Phase 1 best validation accuracy: {phase1_accuracy:.4%}")


# ============================================================
# 7. Phase 2: Fine-tune MobileNetV2
# ============================================================

print("\n" + "=" * 60)
print("PHASE 2: FINE-TUNE MOBILENETV2")
print("=" * 60)

# Continue from the best Phase 1 checkpoint.
model = keras.models.load_model(PHASE1_BEST_PATH)
base_model = model.get_layer("mobilenetv2_1.00_224")

base_model.trainable = True

for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

print(
    "Trainable MobileNetV2 layers:",
    sum(layer.trainable for layer in base_model.layers),
)

compile_model(learning_rate=1e-5)

with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=make_callbacks(PHASE2_BEST_PATH),
    )

if not PHASE2_BEST_PATH.exists():
    raise FileNotFoundError("Phase 2 checkpoint was not created.")

phase2_model = keras.models.load_model(PHASE2_BEST_PATH)
phase2_loss, phase2_accuracy = phase2_model.evaluate(
    val_ds, verbose=0
)

print(f"Phase 2 best validation loss: {phase2_loss:.4f}")
print(f"Phase 2 best validation accuracy: {phase2_accuracy:.4%}")


# ============================================================
# 8. Select the best checkpoint across both phases
# ============================================================

if phase1_loss <= phase2_loss:
    best_model = phase1_model
    selected_phase = "Phase 1"
else:
    best_model = phase2_model
    selected_phase = "Phase 2"

print(f"\nSelected checkpoint: {selected_phase}")
print(f"Selected validation loss: {min(phase1_loss, phase2_loss):.4f}")

# Save the selected V4 best and final models.
best_model.save(BEST_PATH)
best_model.save(FINAL_PATH)

LABELS_PATH.write_text(
    json.dumps(class_names, indent=2),
    encoding="utf-8",
)

print("Saved best model:", BEST_PATH)
print("Saved final model:", FINAL_PATH)
print("Saved class labels:", LABELS_PATH)


# ============================================================
# 9. Evaluation and reports
# ============================================================

print("\nEvaluating selected V4 model...")
loss, accuracy = best_model.evaluate(val_ds, verbose=1)

print("\nGenerating predictions...")
probabilities = best_model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

y_true = np.concatenate(
    [labels.numpy() for _, labels in val_ds]
)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

report_path = REPORT_DIR / "classification_report.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
)

fig, ax = plt.subplots(figsize=(15, 13))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=[
        name.replace("Tomato___", "").replace("_", " ")
        for name in class_names
    ],
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="viridis",
    colorbar=False,
)

ax.set_title("TomatoDoc MobileNetV2 V4 Confusion Matrix")
fig.tight_layout()

matrix_path = REPORT_DIR / "confusion_matrix.png"
fig.savefig(matrix_path, dpi=160, bbox_inches="tight")
plt.close(fig)

print("\nPER-CLASS CLASSIFICATION REPORT")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0,
    )
)

print("\nV4 TRAINING EXPERIMENT COMPLETE")
print(f"Best model: {BEST_PATH}")
print(f"Final model: {FINAL_PATH}")
print(f"Labels: {LABELS_PATH}")
print(f"Confusion matrix: {matrix_path}")
print(f"Classification report: {report_path}")
print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Correct predictions: {(y_true == y_pred).sum()}/{len(y_true)}")
print(f"Incorrect predictions: {(y_true != y_pred).sum()}/{len(y_true)}")
