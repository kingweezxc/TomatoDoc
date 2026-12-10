
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"
MODEL_PATH = ROOT / "ai/models/tomatodoc_mobilenetv2_tuned_v2_best.keras"
OUTPUT_DIR = ROOT / "ai/reports/mobilenetv2_tuned_v2/mistakes"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
MAX_PER_CLASS = 24

# Focus on classes that need improvement.
FOCUS_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading model...")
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

print("Predicting images...")
probs = model.predict(ds, verbose=1)
y_pred = np.argmax(probs, axis=1)

mistakes = np.where(y_true != y_pred)[0]

if len(mistakes) == 0:
    print("No misclassified images found.")
    raise SystemExit

print(f"Total mistakes: {len(mistakes)}")

for class_name in FOCUS_CLASSES:
    if class_name not in class_names:
        print(f"Class not found, skipping: {class_name}")
        continue

    class_id = class_names.index(class_name)

    # Select mistakes where this is the actual class.
    class_mistakes = mistakes[y_true[mistakes] == class_id]
    class_mistakes = class_mistakes[:MAX_PER_CLASS]

    if len(class_mistakes) == 0:
        print(f"No mistakes for {class_name}")
        continue

    cols = 4
    rows = int(np.ceil(len(class_mistakes) / cols))

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(16, 4.5 * rows),
        squeeze=False,
    )
    axes = axes.flatten()

    for ax, idx in zip(axes, class_mistakes):
        image = keras.utils.load_img(
            paths[idx],
            target_size=IMAGE_SIZE,
        )
        ax.imshow(image)

        predicted_name = class_names[y_pred[idx]]
        confidence = probs[idx, y_pred[idx]] * 100

        ax.set_title(
            f"Actual: {class_name.replace('Tomato___', '')}\n"
            f"Predicted: {predicted_name.replace('Tomato___', '')}\n"
            f"Confidence: {confidence:.1f}%",
            fontsize=9,
            wrap=True,
        )
        ax.axis("off")

    for ax in axes[len(class_mistakes):]:
        ax.axis("off")

    fig.suptitle(
        f"Misclassified: {class_name.replace('Tomato___', '')} "
        f"({len(class_mistakes)} images shown)",
        fontsize=15,
    )
    fig.tight_layout()

    output = OUTPUT_DIR / f"{class_name.replace('Tomato___', '')}_mistakes.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")

print("\nDone! Contact sheets are in:", OUTPUT_DIR)
