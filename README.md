# 🔍 Custom Object Detection with YOLOv8 + Streamlit

Fine-tune YOLOv8 on any object from a Kaggle dataset and deploy it as a
Streamlit web app with image, video, and webcam inference.

---

## 📁 Project Structure

```
object-detection-project/
├── train.py          ← Fine-tuning script (download + train)
├── app.py            ← Streamlit web app
├── requirements.txt
├── README.md
├── data/             ← Created automatically by train.py
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/         ← (optional)
│       ├── images/
│       └── labels/
└── runs/
    └── train/
        └── custom_detector/
            └── weights/
                ├── best.pt     ← ✅ Use this in app.py
                └── last.pt
```

---

## 🚀 Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> **On Apple Silicon (M1/M2/M3):** PyTorch ships with MPS support.  
> Set `"device": "mps"` in `train.py` for faster training.

---

### 2 — Set up Roboflow API

1. Go to **https://www.roboflow.com/settings
2. Search for your desired dataset and download as code snippet
3. Paste it in the code and your API key in the CONFIG dictionary
   ```

---

### 3 — Find a dataset on Kaggle

1. Browse **https://www.kaggle.com/datasets**
2. Search for your object (e.g., "helmet detection", "cat breeds", "crack detection")
3. Filter by **Format: YOLO** for easiest compatibility
4. Copy the dataset slug from the URL:  
   `kaggle.com/datasets/`**`username/dataset-name`**

**Recommended Kaggle YOLO datasets to start with:**

| Object | Slug |
|--------|------|
| Car license plates | `andrewmvd/car-plate-detection` |
| Helmets / PPE | `andrewmvd/hard-hat-detection` |
| Face masks | `andrewmvd/face-mask-detection` |
| Playing cards | `jaypradipshah/the-complete-playing-card-dataset` |
| Cats & dogs | `andrewmvd/oxford-iiit-pet-dataset` |

---

### 4 — Configure `train.py`

Open `train.py` and edit the `CONFIG` dict at the top:

```python
CONFIG = {
    "kaggle_dataset":    "username/your-dataset-name",  # ← paste slug here
    "class_names":       ["helmet", "no_helmet"],        # ← your classes
    "use_existing_yaml": True,                           # ← True if dataset has data.yaml
    "model_size":        "yolov8n",   # CPU: yolov8n | GPU: yolov8s or yolov8m
    "epochs":            50,
    "batch_size":        8,           # reduce to 4 if RAM is limited
    "device":            "cpu",       # "cpu" | "0" (CUDA) | "mps" (Apple Silicon)
}
```

> 💡 **Tip:** Most YOLO datasets on Kaggle ship with a `data.yaml`.  
> Set `"use_existing_yaml": True` and `"existing_yaml_path": "data/data.yaml"`.

---

### 5 — Train

```bash
python train.py
```

Or with CLI overrides:
```bash
# Use GPU
python train.py --device 0

# Skip re-downloading (dataset already present)
python train.py --skip-download --device 0 --epochs 100
```

Training output lives in `runs/train/custom_detector/`. Open
`runs/train/custom_detector/results.png` to see your training curves.

---

### 6 — Run the Streamlit app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

The app auto-detects the trained model at
`runs/train/custom_detector/weights/best.pt`.
You can also paste any other `.pt` path in the sidebar.

---

## ☁️ Google Colab Training

Paste this into a Colab cell to train on a free T4 GPU:

```python
# Install
!pip install ultralytics kaggle -q

# Upload your kaggle.json
from google.colab import files
files.upload()  # select kaggle.json

import os, shutil
os.makedirs("/root/.kaggle", exist_ok=True)
shutil.move("kaggle.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 0o600)

# Clone / upload your project files, then:
!python train.py --device 0
```

After training, download `best.pt`:
```python
from google.colab import files
files.download("runs/train/custom_detector/weights/best.pt")
```

Then copy it into your local project and run the Streamlit app locally.

---

## 🌐 Deploying the Streamlit App

### Option A — Streamlit Community Cloud (free)

1. Push this project to a **public GitHub repo**
2. Include `best.pt` (or use Git LFS for large files)
3. Go to **https://share.streamlit.io** → New app → connect your repo
4. Set main file to `app.py`

> ⚠️ Webcam mode won't work on cloud — use image / video upload instead.

### Option B — Hugging Face Spaces (free, supports larger models)

1. Create a Space at **https://huggingface.co/spaces**
2. Choose **Streamlit** as the SDK
3. Push your files (including `best.pt`)

---

## 🛠️ Tips & Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA out of memory` | Lower `batch_size` (4 or 2) or switch to `yolov8n` |
| `No module named 'ultralytics'` | `pip install ultralytics` |
| `403 Forbidden` from Kaggle | Accept the dataset's competition rules on the website |
| Low mAP after training | Add more epochs, use a larger model, or get more data |
| Streamlit app slow on CPU | Use `yolov8n` and resize input images before inference |
| Dataset has no `valid/` split | Use `roboflow` to split or set `val` to `train` temporarily |

---

## 📊 Understanding Training Metrics

| Metric | What it means |
|--------|---------------|
| `mAP50` | Mean Average Precision at 50% IoU — main accuracy metric |
| `mAP50-95` | Stricter metric averaged over IoU thresholds 0.5–0.95 |
| `Precision` | Of all detections, how many were correct |
| `Recall` | Of all ground-truth objects, how many were found |
| `box_loss` | Bounding box regression loss |
| `cls_loss` | Classification loss |

A good model has `mAP50 > 0.75`. With a clean dataset and 50 epochs you
can often reach `mAP50 > 0.85`.
