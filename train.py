"""
train.py — Fine-tune YOLOv8 on a Roboflow dataset
===================================================
Usage:
  1. Set the CONFIG variables below.
  2. Run:  python train.py
"""

import os
import yaml
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file


# ── CONFIGURE YOUR PROJECT HERE ──────────────────────────────────────────────
CONFIG = {
    # ── Roboflow dataset ───────────────────────────────────────────────
    "roboflow_api_key":  os.getenv("ROBOFLOW_API_KEY"),
    "roboflow_workspace": "facemaskdetection-zvlot",
    "roboflow_project":   "face-mask-y1vsd",
    "roboflow_version":   1,

    # Directory the dataset gets downloaded into
    "data_dir": "data",

    # Set to True — Roboflow always generates a clean data.yaml
    "use_existing_yaml": True,
    "existing_yaml_path": "data/data.yaml",  # script auto-searches if not here

    # ── Model ──────────────────────────────────────────────────────────
    # Sizes: yolov8n (nano) < yolov8s < yolov8m < yolov8l < yolov8x
    #   CPU training  → yolov8n  (fastest, lightest)
    #   Colab T4 GPU  → yolov8s or yolov8m  (good accuracy + speed)
    "model_size": "yolov8n",

    # ── Training hyperparameters ───────────────────────────────────────
    "epochs":     100,
    "batch_size": 8,       # Reduce to 4 on CPU if memory is tight
    "image_size": 640,
    "patience":   25,      # Early-stopping: stop if no improvement for N epochs

    # ── Device ────────────────────────────────────────────────────────
    # "cpu"  → local machine without GPU
    # "0"    → first CUDA GPU (Google Colab / local GPU)
    # "mps"  → Apple Silicon GPU
    "device": "0",

    # ── Output ────────────────────────────────────────────────────────
    "project": "runs/train",
    "run_name": "mask_detector_v2",
}
# ─────────────────────────────────────────────────────────────────────────────


def download_dataset(api_key: str, workspace: str, project: str, version: int, output_dir: str) -> Path:
    """Download a Roboflow dataset in YOLOv8 format. Skips if data already exists."""
    output_path = Path(output_dir)

    # Skip if already downloaded
    if output_path.exists() and any(output_path.iterdir()):
        print(f"✅ Data folder already exists — skipping download.")
        return output_path

    try:
        from roboflow import Roboflow
    except ImportError:
        raise ImportError("Install roboflow:  pip install roboflow")

    print(f"\n📦 Downloading Roboflow dataset: {workspace}/{project} v{version}")
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8", location=str(output_path))
    print(f"✅ Dataset saved to: {output_path.resolve()}")
    return output_path


def find_yaml(data_dir: str, hint_path: str) -> str:
    """Find data.yaml — checks hint_path first, then searches recursively."""
    if Path(hint_path).exists():
        return hint_path

    print(f"⚠️  data.yaml not at '{hint_path}' — searching inside '{data_dir}'...")
    yaml_files = list(Path(data_dir).rglob("*.yaml"))
    if not yaml_files:
        raise FileNotFoundError(
            f"No .yaml file found inside '{data_dir}'."
            " Set 'use_existing_yaml': False to auto-generate one."
        )
    found = str(yaml_files[0])
    print(f"✅ Found yaml at: {found}")
    return found


def find_images_subpath(data_abs: str, split: str) -> str:
    """Find relative path from data_abs to the images folder for a given split.
    Handles flat (train/images) and nested (train/train/images) structures.
    """
    candidates = list(Path(data_abs, split).rglob("images"))
    if candidates:
        return str(candidates[0].relative_to(data_abs))
    return f"{split}/images"  # fallback


def fix_yaml_paths(yaml_path: str, data_dir: str) -> str:
    """
    Rewrite a dataset.yaml so its paths point to the correct local data folder.
    Auto-detects nested structures like train/train/images.
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_abs = str(Path(data_dir).resolve())

    train_path = find_images_subpath(data_abs, "train")
    val_path   = find_images_subpath(data_abs, "valid")
    test_path  = find_images_subpath(data_abs, "test")

    fixed = {
        "path":  data_abs,
        "train": train_path,
        "val":   val_path,
        "test":  test_path,
        "nc":    cfg.get("nc", len(cfg.get("names", []))),
        "names": cfg.get("names", []),
    }

    fixed_path = str(Path(yaml_path).parent / "data_fixed.yaml")
    with open(fixed_path, "w") as f:
        yaml.dump(fixed, f, default_flow_style=False, sort_keys=False)

    print(f"✅ Fixed yaml written to: {fixed_path}")
    print(f"   train → {train_path}")
    print(f"   val   → {val_path}")
    return fixed_path


def create_data_yaml(data_dir: str, class_names: list, yaml_path: str = "data.yaml") -> str:
    """
    Generate a YOLO-format data.yaml.

    Expected directory structure inside data_dir:
        train/
          images/   ← training images (.jpg / .png)
          labels/   ← YOLO txt annotations
        valid/
          images/
          labels/
        test/          ← optional
          images/
          labels/
    """
    cfg = {
        "path":  str(Path(data_dir).resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    len(class_names),
        "names": class_names,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"✅ data.yaml written to: {yaml_path}")
    print(f"   Classes ({len(class_names)}): {class_names}")
    return yaml_path


def train(cfg: dict) -> None:
    """Fine-tune YOLOv8 with the given config."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("Install ultralytics:  pip install ultralytics")

    model_name = f"{cfg['model_size']}.pt"
    print(f"\n🚀 Loading base model: {model_name}")
    model = YOLO(model_name)

    print(f"\n🏋️  Starting fine-tuning on device='{cfg['device']}'")
    print(f"   Epochs: {cfg['epochs']} | Batch: {cfg['batch_size']} | ImgSz: {cfg['image_size']}\n")

    model.train(
        data=cfg["data_yaml"],
        epochs=cfg["epochs"],
        imgsz=cfg["image_size"],
        batch=cfg["batch_size"],
        device=cfg["device"],
        patience=cfg["patience"],
        project=cfg["project"],
        name=cfg["run_name"],
        save=True,
        plots=True,
        verbose=True,
    )

    best_weights = Path(cfg["project"]) / cfg["run_name"] / "weights" / "best.pt"
    print(f"\n✅ Training complete!")
    print(f"   Best model weights → {best_weights.resolve()}")
    print(f"\n   Run your Streamlit app:")
    print(f"   streamlit run app.py")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on a Roboflow dataset")
    parser.add_argument("--device", type=str, help="Override device (cpu / 0 / mps)")
    parser.add_argument("--epochs", type=int, help="Override number of epochs")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download (dataset already present)")
    args = parser.parse_args()

    # Apply CLI overrides
    if args.device:
        CONFIG["device"] = args.device
    if args.epochs:
        CONFIG["epochs"] = args.epochs

    # ── Step 1: Download from Roboflow ────────────────────────────────
    if not args.skip_download:
        download_dataset(
            api_key=CONFIG["roboflow_api_key"],
            workspace=CONFIG["roboflow_workspace"],
            project=CONFIG["roboflow_project"],
            version=CONFIG["roboflow_version"],
            output_dir=CONFIG["data_dir"],
        )
    else:
        print("⏭️  Skipping dataset download.")

    # ── Step 2: Resolve data.yaml ─────────────────────────────────────
    if CONFIG["use_existing_yaml"]:
        # Auto-searches the data folder if not at the hinted path
        data_yaml = find_yaml(CONFIG["data_dir"], CONFIG["existing_yaml_path"])
        # Fix any hardcoded paths (common in Kaggle-uploaded datasets)
        data_yaml = fix_yaml_paths(data_yaml, CONFIG["data_dir"])
    else:
        data_yaml = create_data_yaml(
            data_dir=CONFIG["data_dir"],
            class_names=CONFIG["class_names"],
        )

    CONFIG["data_yaml"] = data_yaml

    # ── Step 3: Train ─────────────────────────────────────────────────
    train(CONFIG)


if __name__ == "__main__":
    main()
