
from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(1337)

ROOT = Path.home() / "projects" / "TomatoDoc"
TRAIN_DIR = ROOT / "ai/dataset/raw/tomato/train"
VAL_DIR = ROOT / "ai/dataset/raw/tomato/val"
MODEL_DIR = ROOT / "ai/models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
NUM_CLASSES = 10

BEST_PATH = MODEL_DIR / "tomatodoc_mobilenetv2_tuned_v1_best.keras"
FINAL_PATH = MODEL_DIR / "tomatodoc_mobilenetv2_tuned_v1_final.keras"
LABELS_PATH = MODEL_DIR / "mobilenetv2_tuned_v1_class_names.json"

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))

# Load datasets
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=1337,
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
        f"Expected {NUM_CLASSES} classes, found {len(class_names)}: "
        f"{class_names}"
    )

if class_names != val_ds.class_names:
    raise ValueError("Training and validation class names do not match.")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# MobileNetV2 preprocessing expects pixel values in [-1, 1].
augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
], name="augmentation")

base_model = keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
x = augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs)


# Training configuration
HEAD_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LAYERS = 30

def compile_model(learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

# Keep the best validation-accuracy checkpoint across both phases.
checkpoint = keras.callbacks.ModelCheckpoint(
    BEST_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

def make_callbacks():
    return [
        checkpoint,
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
    ]

device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"

# Phase 1: Train the classifier head with the pretrained base frozen.
print("\nPhase 1: Training the classification head...")
base_model.trainable = False
compile_model(0.001)

with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=make_callbacks(),
    )

# Phase 2: Fine-tune the last selected layers.
print("\nPhase 2: Fine-tuning MobileNetV2...")
base_model.trainable = True

# Freeze earlier layers and Batch Normalization layers.
for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

compile_model(1e-5)

with tf.device(device):
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=make_callbacks(),
    )

# Restore the best checkpoint from either phase before final evaluation.
best_model = keras.models.load_model(BEST_PATH)
loss, accuracy = best_model.evaluate(val_ds, verbose=1)

# Save the best evaluated model under a separate experimental filename.
best_model.save(FINAL_PATH)

LABELS_PATH.write_text(
    json.dumps(class_names, indent=2),
    encoding="utf-8",
)

print("\nTraining complete!")
print(f"Best model: {BEST_PATH}")
print(f"Final model: {FINAL_PATH}")
print(f"Labels: {LABELS_PATH}")
print(f"Best-checkpoint validation loss: {loss:.4f}")
print(f"Best-checkpoint validation accuracy: {accuracy * 100:.2f}%")

