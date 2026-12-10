
from pathlib import Path
import json
import sys
import numpy as np
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"

# Use the MobileNetV2 model
MODEL_PATH = ROOT / "ai" / "models" / "tomatodoc_mobilenetv2_best.keras"
LABELS_PATH = ROOT / "ai" / "models" / "mobilenetv2_class_names.json"

IMAGE_SIZE = (224, 224)


def main():
    if len(sys.argv) != 2:
        print('Usage: python ai/predict_leaf.py "path/to/leaf.jpg"')
        return

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        return

    if not MODEL_PATH.is_file():
        print(f"Model not found: {MODEL_PATH}")
        return

    if not LABELS_PATH.is_file():
        print(f"Labels not found: {LABELS_PATH}")
        return

    print("Loading MobileNetV2 model...")
    model = keras.models.load_model(MODEL_PATH)

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    image = keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = keras.utils.img_to_array(image)

    # Apply the same preprocessing used during MobileNetV2 training.
    image_array = keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    top_indices = np.argsort(predictions)[-3:][::-1]

    print("\n--- TomatoDoc MobileNetV2 Prediction ---")
    print(f"Image: {image_path.name}")
    print(f"Prediction: {class_names[int(top_indices[0])]}")
    print(f"Confidence: {predictions[top_indices[0]] * 100:.2f}%")

    print("\nTop 3 predictions:")
    for index in top_indices:
        print(
            f"{class_names[int(index)]}: "
            f"{predictions[index] * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
