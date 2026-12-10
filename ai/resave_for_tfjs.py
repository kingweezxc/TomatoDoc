"""Rebuild each model for inference only (no augmentation/dropout), check it
matches the original, and save a plain TF SavedModel for the tfjs converter.
Run inside ~/tfjs-env:  python ai/resave_for_tfjs.py 1.0"""
import sys, shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras

ROOT = Path.home() / "projects" / "TomatoDoc"
v = sys.argv[1]
models = {
    "disease": ROOT / "ai/models/tomatodoc_mobilenetv2_v5_field_best.keras",
    "gate": ROOT / "ai/models/tomatodoc_leaf_gate_best.keras",
}
for name, path in models.items():
    print(f"\n{name}: loading {path.name} (Keras {keras.__version__}, TF {tf.__version__})")
    original = keras.models.load_model(path, compile=False)
    size = original.input_shape[1]
    names = [l.name for l in original.layers]
    base_i = next(i for i, l in enumerate(original.layers)
                  if isinstance(l, keras.Model) and "mobilenetv2" in l.name)
    tail = [l for l in original.layers[base_i + 1:] if not isinstance(l, keras.layers.Dropout)]
    print("  layers:", names)
    print("  keeping:", [original.layers[base_i].name] + [l.name for l in tail])

    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = original.layers[base_i](x, training=False)
    for layer in tail:
        x = layer(x)
    clean = keras.Model(inputs, x, name=f"{name}_inference")

    test = np.random.default_rng(0).uniform(0, 255, (4, size, size, 3)).astype("float32")
    diff = float(np.max(np.abs(original(test, training=False).numpy() - clean(test).numpy())))
    print(f"  max difference vs original: {diff:.2e}")
    if diff > 1e-4:
        sys.exit("  Rebuilt model does not match the original. Stopping.")

    @tf.function(input_signature=[tf.TensorSpec([None, size, size, 3], tf.float32, name="image")])
    def serve(image):
        return {"output": clean(image, training=False)}

    module = tf.Module()
    module.model = clean
    dest = ROOT / f"ai/export/{v}_{name}_savedmodel"
    shutil.rmtree(dest, ignore_errors=True)
    tf.saved_model.save(module, str(dest), signatures={"serving_default": serve})
    print(f"  Saved {dest}")
