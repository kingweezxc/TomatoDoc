
from pathlib import Path
import csv
import numpy as np
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"
MODEL_PATH = ROOT / "ai/models/tomatodoc_mobilenetv2_tuned_v3_best.keras"
OUTPUT_PATH = ROOT / "ai/reports/mobilenetv2_tuned_v3/misclassified_images.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading V3 model...")
model = keras.models.load_model(MODEL_PATH)

print("Loading validation dataset...")
ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

paths = ds.file_paths
class_names = ds.class_names
y_true = np.concatenate([y.numpy() for _, y in ds])

print("Predicting...")
probabilities = model.predict(ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

mistakes = np.where(y_true != y_pred)[0]

with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow([
        "image_path",
        "actual_class",
        "predicted_class",
        "confidence_percent",
    ])

    for index in mistakes:
        writer.writerow([
            paths[index],
            class_names[y_true[index]],
            class_names[y_pred[index]],
            round(float(probabilities[index, y_pred[index]]) * 100, 2),
        ])

print(f"\nTotal mistakes: {len(mistakes)}")
print(f"CSV saved to: {OUTPUT_PATH}")
