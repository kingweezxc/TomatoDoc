
from pathlib import Path
import json
import numpy as np
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL_DIR = ROOT / "ai" / "dataset" / "raw" / "tomato" / "val"
MODEL_PATH = ROOT / "ai" / "models" / "tomatodoc_best.keras"
LABELS_PATH = ROOT / "ai" / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

with open(LABELS_PATH, encoding="utf-8") as f:
    class_names = json.load(f)

model = keras.models.load_model(MODEL_PATH)

ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

paths = ds.file_paths
true_labels = np.concatenate([y.numpy() for _, y in ds])
probabilities = model.predict(ds, verbose=1)
predicted_labels = probabilities.argmax(axis=1)

mistakes = []

for i, (actual, predicted) in enumerate(
    zip(true_labels, predicted_labels)
):
    if actual != predicted:
        confidence = float(probabilities[i, predicted])
        mistakes.append((
            class_names[actual],
            class_names[predicted],
            confidence,
            paths[i]
        ))

mistakes.sort(key=lambda item: item[2], reverse=True)

output = ROOT / "ai" / "misclassified_images.txt"

with open(output, "w", encoding="utf-8") as f:
    f.write(f"Total mistakes: {len(mistakes)}\n\n")
    for actual, predicted, confidence, path in mistakes:
        f.write(f"Actual: {actual}\n")
        f.write(f"Predicted: {predicted}\n")
        f.write(f"Confidence: {confidence:.2%}\n")
        f.write(f"Image: {path}\n\n")

print(f"Misclassified images: {len(mistakes)}")
print(f"Report saved to: {output}")
print("\nFirst 15 mistakes:")

for actual, predicted, confidence, path in mistakes[:15]:
    print(f"\nActual: {actual}")
    print(f"Predicted: {predicted} ({confidence:.2%})")
    print(f"Image: {path}")
