"""Convert the inference SavedModels to .tflite and check they match the
original .keras models on real photos. Run in ~/tfjs-env:
    python ai/convert_tflite.py 1.1"""
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import keras
from PIL import Image, ImageOps

ROOT = Path.home() / "projects" / "TomatoDoc"
v = sys.argv[1] if len(sys.argv) > 1 else "1.1"
pairs = {
    "disease": ("tomatodoc_mobilenetv2_v5_field_best", ROOT / "ai/models/tomatodoc_mobilenetv2_v5_field_best.keras"),
    "gate": ("tomatodoc_leaf_gate_best", ROOT / "ai/models/tomatodoc_leaf_gate_best.keras"),
}
photos = sorted((ROOT / "ai/gate_test/field_tomato").glob("*.jpg"))[:10]
photos += sorted((ROOT / "ai/dataset/plantdoc_test").rglob("*.jpg"))[::7][:10]
batch = np.stack([np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                  .resize((224, 224), Image.BILINEAR), dtype="float32") for p in photos])
print(f"Checking on {len(batch)} real photos")
for name, (stem, keras_path) in pairs.items():
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    loaded = tf.saved_model.load(str(ROOT / f"ai/export/{v}_{name}_savedmodel"))
    frozen = convert_variables_to_constants_v2(loaded.signatures["serving_default"])
    conv = tf.lite.TFLiteConverter.from_concrete_functions([frozen], loaded)
    out = ROOT / f"ai/models/{stem}.tflite"
    out.write_bytes(conv.convert())
    it = tf.lite.Interpreter(model_path=str(out)); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    lite = []
    for row in batch:
        it.set_tensor(i["index"], row[None]); it.invoke(); lite.append(it.get_tensor(o["index"])[0])
    lite = np.array(lite)
    ref = keras.models.load_model(keras_path, compile=False)(batch, training=False).numpy()
    diff = float(np.abs(lite - ref).max())
    same = (lite.argmax(1) == ref.argmax(1)).mean() if name == "disease" else ((lite > .9) == (ref > .9)).mean()
    print(f"{name}: {out.name} {out.stat().st_size/1e6:.1f} MB | max difference {diff:.2e} | same decision {same*100:.0f}%")
