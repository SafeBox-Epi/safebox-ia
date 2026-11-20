"""Public SafeBox v3 inference, independent of Gradio and training.

analyze_image accepts a PIL image, an image path or encoded image bytes.
It returns a JSON-serializable dict. Bounding boxes are XYXY pixel coordinates
in the full-size RGB image after applying EXIF orientation, without resizing.
No detections is represented by an empty list. No compliance decision is made.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading

from PIL import Image, ImageOps, UnidentifiedImageError

from app.src.runtime import ROOT, runtime_settings

MODEL_PATH = ROOT / "models/safebox-yolo26m-v3/best.pt"
CLASS_NAMES = {0: "person", 1: "helmet", 2: "vest", 3: "mask", 4: "goggles"}
DISPLAY_NAMES = {0: "Pessoa", 1: "Capacete", 2: "Colete", 3: "Máscara", 4: "Óculos"}
CONFIDENCE = 0.25
_LOCK = threading.Lock()
_model = None
_device = None


def prepare_image(image: Image.Image | str | os.PathLike | bytes | bytearray) -> Image.Image:
    """Decode and orient a copy; never modify the caller's image or file."""
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        source = io.BytesIO(image)
    elif isinstance(image, (str, os.PathLike)):
        source = image
    else:
        raise TypeError("Envie uma imagem PIL, caminho de arquivo ou bytes de imagem.")
    try:
        with Image.open(source) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        if isinstance(exc, FileNotFoundError):
            raise
        raise ValueError("Não foi possível decodificar a imagem enviada.") from exc


def _load_model():
    """Load only the saved v3 checkpoint, after verifying its integrity."""
    runtime_settings()
    metadata = json.loads(MODEL_PATH.with_name("metadata.json").read_text())
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != metadata["sha256"]:
        raise RuntimeError("O arquivo do modelo diverge da versão v3 salva.")
    import torch
    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))
    if model.names != CLASS_NAMES:
        raise RuntimeError("Classes incompatíveis com o modelo SafeBox v3.")
    return model, 0 if torch.cuda.is_available() else "cpu"


def analyze_image(image: Image.Image | str | os.PathLike | bytes | bytearray) -> dict:
    """Detect the five SafeBox classes, reusing one model per Python process.

    Each detection includes its class ID, canonical name, Portuguese label,
    confidence score (0..1), and bbox {x1, y1, x2, y2}. Coordinates are floats
    in pixels, measured from the top-left corner of the oriented input image.
    The software should display that orientation and scale these coordinates
    if it renders the image at another size. This function starts no server.
    """
    global _model, _device
    prepared = prepare_image(image)
    width, height = prepared.size
    detections = []
    # Serialize initialization and prediction: the Ultralytics predictor is shared.
    with _LOCK:
        if _model is None:
            _model, _device = _load_model()
        result = _model.predict(
            prepared, imgsz=640, conf=CONFIDENCE, device=_device, verbose=False
        )[0]
        if result.boxes is not None:
            for cls, score, bbox in zip(
                result.boxes.cls.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                result.boxes.xyxy.cpu().tolist(),
                strict=True,
            ):
                cls = int(cls)
                score = float(score)
                if cls not in CLASS_NAMES or not 0 <= score <= 1:
                    raise RuntimeError("Classe ou confiança inválida retornada pelo modelo.")
                if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
                    raise RuntimeError("Coordenadas inválidas retornadas pelo modelo.")
                x1, y1, x2, y2 = (float(v) for v in bbox)
                x1, x2 = (max(0.0, min(width, v)) for v in (x1, x2))
                y1, y2 = (max(0.0, min(height, v)) for v in (y1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append({
                    "class_id": cls,
                    "class_name": CLASS_NAMES[cls],
                    "label": DISPLAY_NAMES[cls],
                    "confidence": score,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                })
    return {
        "model_version": "v3",
        "image": {"width": width, "height": height},
        "detections": detections,
    }
