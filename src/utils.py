"""Utilitas umum: seed deterministik, hashing anti-leakage, dan cek kualitas citra."""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def seed_everything(seed: int = 42) -> None:
    """Kunci semua sumber random agar eksperimen reproducible."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def file_sha256(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_path: Path, hash_size: int = 8) -> str:
    """Difference hash (dHash) 64-bit untuk deteksi near-duplicate antar citra."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def assess_image_quality(pil_image: Image.Image) -> Dict[str, float]:
    """Hitung skor ketajaman (Laplacian variance) & rasio piksel hijau (HSV) menggunakan OpenCV."""
    rgb = np.array(pil_image.convert("RGB"))
    h, w = rgb.shape[:2]

    # Cek ketajaman citra (makin rendah = makin blur)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Advisory check proporsi warna vegetasi (hijau/kuning-hijau daun)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower_leaf = np.array([20, 25, 25])
    upper_leaf = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower_leaf, upper_leaf)
    green_ratio = float(np.count_nonzero(mask) / mask.size)

    return {
        "width": float(w),
        "height": float(h),
        "blur_score": blur_score,
        "green_ratio": green_ratio,
    }


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pretty_label(raw_label: str) -> str:
    return raw_label.replace("___", " — ").replace("_", " ")


def format_image_stats(pil_image: Image.Image) -> Tuple[int, int, str]:
    w, h = pil_image.size
    return w, h, pil_image.mode
