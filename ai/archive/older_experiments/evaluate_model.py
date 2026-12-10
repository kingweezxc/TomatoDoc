
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
PROJECT_ROOT = Path.home() / "projects" / "TomatoDoc"
DATASET_DIR = PROJECT_ROOT / "ai" / "dataset" / "raw" / "tomato"
VAL_DIR = DATASET_DIR / "val"
MODEL_PATH = PROJECT_ROOT / "ai" / "models" / "tomatodoc_best.keras"
LABELS_PATH = PROJECT_ROOT / "ai" / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Load model and class names
model = keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    saved_class_names = json.load(f)

# Load validation data without shuffling
val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if val_ds.class_names != saved_class_names:
    raise ValueError(
        "Class order in validation dataset does not match saved labels."
    )

# Collect actual labels and model predictions
y_true = np.concatenate([labels.numpy() for _, labels in val_ds])
probabilities = model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

# Print overall accuracy
accuracy = np.mean(y_true == y_pred)
print(f"\nValidation accuracy: {accuracy:.2%}")

# Per-class precision, recall, and F1
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(saved_class_names))),
    target_names=saved_class_names,
    digits=4,
    zero_division=0
))

# Confusion matrix
matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(saved_class_names)))
)

print("\nCONFUSION MATRIX")
print("Rows = actual class; columns = predicted class")
print("Class order:", saved_class_names)
print(matrix)

# Identify the most common mistakes
matrix_without_diagonal = matrix.copy()
np.fill_diagonal(matrix_without_diagonal, 0)

print("\nMOST COMMON MISCLASSIFICATIONS")
mistakes = []

for actual_idx in range(len(saved_class_names)):
    for predicted_idx in range(len(saved_class_names)):
        count = matrix_without_diagonal[actual_idx, predicted_idx]
        if count > 0:
            mistakes.append((
                int(count),
                saved_class_names[actual_idx],
                saved_class_names[predicted_idx]
            ))

for count, actual, predicted in sorted(mistakes, reverse=True)[:10]:
    print(f"{actual} -> {predicted}: {count} images")

print("\nEvaluation complete.")
