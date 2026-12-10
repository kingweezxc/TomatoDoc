"""Publish a TomatoDoc detector version for offline use.
STEP 1 export:  python3 ai/export_for_offline.py --version 1.0 --notes "..."
STEP 2 convert: tensorflowjs_converter in ~/tfjs-env (commands printed by step 1)
STEP 3 publish: python3 ai/export_for_offline.py --version 1.0 --publish"""
from datetime import date
from pathlib import Path
import argparse, json, re, shutil, sys

ROOT = Path.home() / "projects" / "TomatoDoc"
MODELS = ROOT / "ai" / "models"
EXPORT = ROOT / "ai" / "export"
WEB = ROOT / "frontend" / "models"
DISEASE_MODEL = MODELS / "tomatodoc_mobilenetv2_v5_field_best.keras"
DISEASE_LABELS = MODELS / "mobilenetv2_v5_field_class_names.json"
GATE_MODEL = MODELS / "tomatodoc_leaf_gate_best.keras"
MIN_DISEASE_CONFIDENCE = 0.50   # same as backend/app.py

p = argparse.ArgumentParser()
p.add_argument("--version", required=True)
p.add_argument("--notes", default="")
p.add_argument("--disease-model", default=str(DISEASE_MODEL))
p.add_argument("--labels", default=str(DISEASE_LABELS))
p.add_argument("--gate-model", default=str(GATE_MODEL))
p.add_argument("--publish", action="store_true")
args = p.parse_args()
if not re.fullmatch(r"[0-9A-Za-z._-]+", args.version):
    sys.exit("Use only letters, numbers, dots, dashes or underscores in --version.")
version_dir = WEB / args.version
pending_file = version_dir / "pending.json"

def publish():
    if not pending_file.is_file():
        sys.exit(f"Run step 1 for version {args.version} first.")
    config = json.loads(pending_file.read_text(encoding="utf-8"))
    for part in ("disease", "gate"):
        mj = version_dir / part / "model.json"
        if not mj.is_file():
            sys.exit(f"Not converted yet: {mj}")
        for group in json.loads(mj.read_text(encoding="utf-8")).get("weightsManifest", []):
            for name in group.get("paths", []):
                if not (version_dir / part / name).is_file():
                    sys.exit(f"Missing weight file: {version_dir / part / name}")
    (WEB / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Published detector version {args.version}.")
    print("Phones that open TomatoDoc online will now see 'New update available'.")

def export():
    from tensorflow import keras
    sys.path.insert(0, str(ROOT / "backend"))
    import leaf_gate
    dm, lf, gm = map(Path, (args.disease_model, args.labels, args.gate_model))
    for path in (dm, lf, gm):
        if not path.is_file():
            sys.exit(f"Not found: {path}")
    labels = json.loads(lf.read_text(encoding="utf-8"))
    EXPORT.mkdir(parents=True, exist_ok=True)
    for name, path in (("disease", dm), ("gate", gm)):
        print(f"\nExporting {name} model: {path.name}")
        model = keras.models.load_model(path)
        if name == "disease" and model.output_shape[-1] != len(labels):
            sys.exit(f"Model has {model.output_shape[-1]} outputs but {len(labels)} labels.")
        dest = EXPORT / f"{args.version}_{name}_savedmodel"
        shutil.rmtree(dest, ignore_errors=True)
        model.export(str(dest))
    version_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_version": args.version, "released": date.today().isoformat(),
        "notes": args.notes, "labels": labels,
        "disease_path": f"/models/{args.version}/disease/",
        "gate_path": f"/models/{args.version}/gate/",
        "image_size": 224,
        "min_plant_ratio": leaf_gate.MIN_PLANT_RATIO,
        "tomato_min_prob": leaf_gate.TOMATO_MIN_PROB,
        "min_disease_confidence": MIN_DISEASE_CONFIDENCE,
        "disease_model_file": dm.name, "gate_model_file": gm.name,
    }
    pending_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nExported version {args.version} ({len(labels)} classes). Now convert it in ~/tfjs-env.")

publish() if args.publish else export()
