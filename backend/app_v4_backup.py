from pathlib import Path
import json
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

import threading

import leaf_gate
import fpa_sync

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
AI_DIR = ROOT / "ai"
FRONTEND_DIR = ROOT / "frontend"

MODEL_PATH = Path(os.environ.get(
    "TOMATODOC_MODEL",
    str(AI_DIR / "models" / "tomatodoc_mobilenetv2_tuned_v4_logged_best.keras")
))

LABELS_PATH = Path(os.environ.get(
    "TOMATODOC_LABELS",
    str(AI_DIR / "models" / "mobilenetv2_tuned_v4_logged_class_names.json")
))

IMAGE_SIZE = (224, 224)
MAX_IMAGE_BYTES = 12 * 1024 * 1024

# Below this disease-model confidence the photo is treated as unclear.
MIN_DISEASE_CONFIDENCE = 0.50

REJECT_MESSAGES = {
    "no_leaf": (
        "No leaf was found in this photo. Take a close photo of one "
        "tomato leaf so it fills most of the frame."
    ),
    "not_tomato": (
        "This does not look like a tomato leaf. TomatoDoc can only check "
        "tomato leaves."
    ),
    "animal": (
        "This photo does not look like a tomato leaf. "
        "Please scan a tomato leaf."
    ),
    "unclear": (
        "TomatoDoc could not identify this leaf clearly. Retake the photo "
        "in good light with one leaf filling the frame."
    ),
}

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES

_model = None
_class_names = None


# ------------------------------------------------------------
# Load V4 model and matching labels
# ------------------------------------------------------------
def load_assets():
    global _model, _class_names

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"V4 model not found: {MODEL_PATH}"
            )

        if not LABELS_PATH.is_file():
            raise FileNotFoundError(
                f"V4 class labels not found: {LABELS_PATH}"
            )

        model = keras.models.load_model(MODEL_PATH)

        with LABELS_PATH.open("r", encoding="utf-8") as f:
            labels = json.load(f)

        if not isinstance(labels, list) or not labels:
            raise ValueError(
                "V4 class labels must be a non-empty JSON list."
            )

        if model.output_shape[-1] != len(labels):
            raise ValueError(
                f"Model outputs {model.output_shape[-1]} classes, "
                f"but the label file contains {len(labels)}."
            )

        if tuple(model.input_shape[1:3]) != IMAGE_SIZE:
            raise ValueError(
                f"Expected model input size {IMAGE_SIZE}, "
                f"but received {model.input_shape}."
            )

        _model = model
        _class_names = labels

    return _model, _class_names


# ------------------------------------------------------------
# Full analysis: leaf gate, then disease model
# (shared by the API and by test_leaf_gate.py)
# ------------------------------------------------------------
def analyze(image):
    """Analyze a 224x224 RGB PIL image.

    Returns (result, rejection_reason). rejection_reason is None when the
    photo was accepted; otherwise it is "no_leaf", "animal", or "unclear".
    """
    gate = leaf_gate.check_leaf(image)
    if not gate["ok"]:
        return {"gate": gate}, gate["reason"]

    model, labels = load_assets()

    # V4 includes MobileNetV2 preprocessing inside the model.
    # Pass RGB pixels in the 0-255 range; do not preprocess again.
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    predictions = np.asarray(
        model.predict(array, verbose=0)
    )[0].astype(float)

    if not np.all(np.isfinite(predictions)):
        raise ValueError("The model returned invalid prediction values.")

    if len(predictions) != len(labels):
        raise ValueError("The prediction and label counts do not match.")

    best_indices = np.argsort(predictions)[::-1][:3]
    best = int(best_indices[0])

    result = {
        "prediction": labels[best],
        "confidence": round(float(predictions[best]) * 100, 2),
        "top3": [
            {
                "class_name": labels[int(i)],
                "confidence": round(float(predictions[int(i)]) * 100, 2),
            }
            for i in best_indices
        ],
        "gate": gate,
    }

    if predictions[best] < MIN_DISEASE_CONFIDENCE:
        return result, "unclear"

    return result, None


# ------------------------------------------------------------
# Frontend
# ------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


# ------------------------------------------------------------
# Health check
# ------------------------------------------------------------
@app.get("/api/health")
def health():
    try:
        model, labels = load_assets()

        return jsonify({
            "status": "ready",
            "model": MODEL_PATH.name,
            "classes": len(labels),
            "image_size": list(IMAGE_SIZE),
            "leaf_check": leaf_gate.gate_mode()
        })

    except Exception:
        app.logger.exception("Health check failed")
        return jsonify({
            "status": "error",
            "error": "The TomatoDoc model is not ready."
        }), 503


# ------------------------------------------------------------
# Disease prediction
# ------------------------------------------------------------
@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({
            "error": "Please upload a leaf image."
        }), 400

    uploaded = request.files["image"]

    if not uploaded.filename:
        return jsonify({
            "error": "No image was selected."
        }), 400

    try:
        image = Image.open(uploaded.stream).convert("RGB")
        # Bilinear resizing matches how Keras resized the training images.
        image = image.resize(IMAGE_SIZE, Image.BILINEAR)

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "The image could not be read. Try a JPG, PNG, or WEBP file."
        }), 400

    try:
        result, rejection = analyze(image)

        if rejection is not None:
            # 422 = the photo was received but cannot be diagnosed.
            return jsonify({
                "error": REJECT_MESSAGES[rejection],
                "rejected": True,
                "reason": rejection,
            }), 422

        result.pop("gate", None)
        return jsonify(result)

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction failed. Please try again."
        }), 500


# ------------------------------------------------------------
# Advisory content (editable file) + FPA product list (auto-updated)
# ------------------------------------------------------------
ADVISORY_PATH = Path(__file__).resolve().parent / "data" / "advisory.json"
_fpa_lock = threading.Lock()
_fpa_status = {"last_error": None, "running": False}


def _refresh_fpa():
    """Background job: download the newest FPA list. Never crashes the app."""
    try:
        fpa_sync.sync()
        _fpa_status["last_error"] = None
        app.logger.info("FPA product list updated.")
    except Exception as error:
        _fpa_status["last_error"] = str(error)
        app.logger.warning("FPA sync failed, keeping previous data: %s", error)
    finally:
        _fpa_status["running"] = False


def refresh_fpa_if_stale():
    with _fpa_lock:
        if _fpa_status["running"]:
            return
        if not fpa_sync.is_stale(fpa_sync.load_cached()):
            return
        _fpa_status["running"] = True
    threading.Thread(target=_refresh_fpa, daemon=True).start()


@app.get("/api/advisory")
def advisory():
    refresh_fpa_if_stale()   # starts a background update when older than 7 days

    try:
        content = json.loads(ADVISORY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        app.logger.exception("Could not read advisory.json")
        return jsonify({"error": "Advisory content is not available."}), 503

    content["fpa"] = fpa_sync.load_cached()   # None until the first sync works
    content["fpa_updating"] = _fpa_status["running"]
    content["fpa_last_error"] = _fpa_status["last_error"]
    return jsonify(content)


# ------------------------------------------------------------
# Upload size error
# ------------------------------------------------------------
@app.errorhandler(413)
def too_large(_error):
    return jsonify({
        "error": "Image is too large. Please use an image under 12 MB."
    }), 413


if __name__ == "__main__":
    refresh_fpa_if_stale()   # check FPA once at startup (in the background)
    # Local development only. Use a production WSGI server when deployed.
    app.run(host="127.0.0.1", port=5000, debug=False)