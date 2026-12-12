"""Food-101 inference service (FA23-BCS-120).

GET  /accuracy -> values from model/metrics.json (written by kaggle/train.py)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
METRIC_KEYS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))
METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
CLASSES = _ckpt["classes"]
IMG = int(_ckpt.get("img_size", 224))
MODEL = torchvision.models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
del _ckpt

# identical to the evaluation transform in kaggle/train.py
TF = transforms.Compose([
    transforms.Resize(int(IMG * 256 / 224)),
    transforms.CenterCrop(IMG),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier", version=str(METRICS.get("model_version")))


@app.get("/")
def root():
    return {"service": "food101", "student_id": METRICS.get("student_id"),
            "model_version": METRICS.get("model_version"), "endpoints": ["/accuracy", "/predict", "/health"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS.get(k) for k in METRIC_KEYS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    with torch.inference_mode():
        probs = MODEL(TF(img).unsqueeze(0)).softmax(1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
