from pathlib import Path
import tensorflow as tf
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"

MODELS = {
    "Original CNN": ROOT / "ai/models/tomatodoc_best.keras",
    "MobileNetV2": ROOT / "ai/models/tomatodoc_mobilenetv2_best.keras",
}

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

print("\nMODEL COMPARISON")
print("-" * 55)

for name, path in MODELS.items():
    print(f"\nEvaluating {name}...")
    model = keras.models.load_model(path)

    loss, accuracy = model.evaluate(val_ds, verbose=1)

    print(f"{name} validation accuracy: {accuracy * 100:.2f}%")
    print(f"{name} validation loss: {loss:.4f}")

print("\nComparison complete.")
