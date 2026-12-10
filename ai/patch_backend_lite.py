"""Make app.py and leaf_gate.py load models through lite_model.load()."""
from pathlib import Path
B = Path.home() / "projects" / "TomatoDoc" / "backend"
edits = {
    "app.py": [
        ("from tensorflow import keras\n", "import lite_model\n"),
        ("keras.models.load_model(MODEL_PATH)", "lite_model.load(MODEL_PATH)"),
    ],
    "leaf_gate.py": [
        ("from tensorflow import keras\n", "import lite_model\n"),
        ("_gate_model = keras.models.load_model(GATE_MODEL_PATH)",
         "_gate_model = lite_model.load(GATE_MODEL_PATH)"),
        ("    global _imagenet_model, _imagenet_labels\n",
         "    global _imagenet_model, _imagenet_labels\n    from tensorflow import keras\n"),
        ("    model, labels = _load_imagenet()\n",
         "    from tensorflow import keras\n    model, labels = _load_imagenet()\n"),
    ],
}
for name, pairs in edits.items():
    f = B / name
    s = f.read_text(encoding="utf-8")
    (B / f"{name}.before_lite").write_text(s, encoding="utf-8")
    for old, new in pairs:
        if new in s:
            continue
        if s.count(old) != 1:
            raise SystemExit(f"{name}: expected one '{old.strip()}' (found {s.count(old)}). {name} not changed.")
        s = s.replace(old, new)
    f.write_text(s, encoding="utf-8")
    print(f"Patched {name} (backup: {name}.before_lite)")
