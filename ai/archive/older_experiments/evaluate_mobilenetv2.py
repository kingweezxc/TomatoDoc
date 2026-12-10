
from pathlib import Path

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"

MODEL_PATH = ROOT / "ai/models/tomatodoc_mobilenetv2_tuned_v1_best.keras"
LABELS_PATH = ROOT / "ai/models/mobilenetv2_tuned_v1_class_names.json"
OUTPUT_DIR = ROOT / "ai/reports/mobilenetv2_tuned_v1"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading MobileNetV2 model...")
model = keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as file:
    saved_class_names = json.load(file)

print("Loading validation dataset...")
val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

class_names = val_ds.class_names

if class_names != saved_class_names:
    raise ValueError(
        "Dataset class order does not match the model labels.\n"
        f"Dataset: {class_names}\n"
        f"Model labels: {saved_class_names}"
    )

print("Evaluating model...")
loss, accuracy = model.evaluate(val_ds, verbose=1)

y_true = np.concatenate([labels.numpy() for _, labels in val_ds])
probabilities = model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

report_path = OUTPUT_DIR / "classification_report.json"
with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=2)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
)

fig, ax = plt.subplots(figsize=(15, 12))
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
    values_format="d",
    colorbar=False,
)
plt.title("TomatoDoc MobileNetV2 Confusion Matrix")
plt.tight_layout()

matrix_path = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(matrix_path, dpi=180, bbox_inches="tight")
plt.close(fig)

mistakes = int(np.sum(y_true != y_pred))

print("\n========== EVALUATION RESULTS ==========")
print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Validation loss: {loss:.4f}")
print(f"Correct predictions: {len(y_true) - mistakes}/{len(y_true)}")
print(f"Incorrect predictions: {mistakes}/{len(y_true)}")

print("\n========== PER-CLASS REPORT ==========")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
)

print("\nEvaluation complete!")
print(f"Confusion matrix: {matrix_path}")
print(f"Classification report: {report_path}")
