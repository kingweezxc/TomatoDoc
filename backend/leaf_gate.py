"""
TomatoDoc leaf gate: rejects photos that are not tomato leaves BEFORE
the disease model runs.

Checks, in order:
1. Plant-colour check: at least MIN_PLANT_RATIO of the pixels must be
   leaf-coloured (green, yellow, or brown, not grey/white/blue).
2a. If the trained gate model exists (ai/models/tomatodoc_leaf_gate_best.keras,
    made by ai/train_tomato_gate.py): it must say "tomato leaf" with at
    least TOMATO_MIN_PROB. This rejects other plants' leaves too.
2b. Otherwise (fallback): a general ImageNet MobileNetV2 rejects photos
    it confidently sees as animals.

The disease model itself is unchanged.
"""

from pathlib import Path
import os

import numpy as np
import lite_model

# ---- Tunable thresholds (record the values you use in the paper) ----
MIN_PLANT_RATIO = 0.08   # share of leaf-coloured pixels required
TOMATO_MIN_PROB = 0.90   # set from the threshold table of train_tomato_gate.py
ANIMAL_MIN_PROB = 0.30   # fallback only

GATE_MODEL_PATH = Path(os.environ.get(
    "TOMATODOC_GATE_MODEL",
    str(Path(__file__).resolve().parents[1]
        / "ai" / "models" / "tomatodoc_leaf_gate_best.tflite"),
))

# ImageNet classes 0-397 are animals; arachnids (69-79) and insects
# (300-326) stay allowed because leaf close-ups are often mistaken for them.
_ALLOWED = set(range(69, 80)) | set(range(300, 327))
ANIMAL_CLASSES = set(range(0, 398)) - _ALLOWED

_gate_model = None
_imagenet_model = None
_imagenet_labels = None


def _load_gate():
    global _gate_model
    if _gate_model is None and GATE_MODEL_PATH.is_file():
        _gate_model = lite_model.load(GATE_MODEL_PATH)
    return _gate_model


def _load_imagenet():
    global _imagenet_model, _imagenet_labels
    from tensorflow import keras
    if _imagenet_model is None:
        _imagenet_model = keras.applications.MobileNetV2(
            weights="imagenet", include_top=True
        )
        try:
            # One row per class, so row i decodes to the name of class i.
            decoded = keras.applications.mobilenet_v2.decode_predictions(
                np.eye(1000, dtype=np.float32), top=1
            )
            _imagenet_labels = [row[0][1] for row in decoded]
        except Exception:
            _imagenet_labels = [str(i) for i in range(1000)]
    return _imagenet_model, _imagenet_labels


def gate_mode():
    """'tomato_gate' when the trained gate model is in use, else 'imagenet'."""
    return "tomato_gate" if _load_gate() is not None else "imagenet"


def plant_pixel_ratio(image):
    """Share of pixels that look like leaf tissue (PIL RGB image)."""
    hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    plant = (hue >= 7) & (hue <= 120) & (sat >= 40) & (val >= 40)
    return float(plant.mean())


def check_leaf(image):
    """Return a dict: ok (bool), reason, and the measured values."""
    ratio = plant_pixel_ratio(image)
    result = {"ok": True, "reason": None, "plant_ratio": round(ratio, 3)}

    if ratio < MIN_PLANT_RATIO:
        result.update(ok=False, reason="no_leaf")
        return result

    gate = _load_gate()
    if gate is not None:
        # The gate model includes its own preprocessing: pass 0-255 pixels.
        array = np.asarray(image, dtype=np.float32)[None, ...]
        prob = float(gate.predict(array, verbose=0).ravel()[0])
        result["tomato_prob"] = round(prob, 3)
        if prob < TOMATO_MIN_PROB:
            result.update(ok=False, reason="not_tomato")
        return result

    from tensorflow import keras
    model, labels = _load_imagenet()
    array = keras.applications.mobilenet_v2.preprocess_input(
        np.asarray(image, dtype=np.float32)[None, ...]
    )
    probs = model.predict(array, verbose=0)[0]
    index = int(np.argmax(probs))
    result.update(imagenet_label=labels[index],
                  imagenet_prob=round(float(probs[index]), 3))
    if index in ANIMAL_CLASSES and probs[index] >= ANIMAL_MIN_PROB:
        result.update(ok=False, reason="animal")
    return result