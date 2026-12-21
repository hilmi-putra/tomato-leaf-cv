"""Konfigurasi terpusat untuk pipeline klasifikasi penyakit daun tomat."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Standar normalisasi ImageNet (sesuai bobot pre-trained torchvision)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 224
DEFAULT_SEED = 42

# 6 kelas representatif PlantVillage Tomato (semua >= 950 citra, mirip secara visual)
# Catatan: Tomato___Tomato_mosaic_virus (~373 citra) sengaja tidak dipilih (< 500/kelas).
RECOMMENDED_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___healthy",
]

# Ambang batas pengaman inferensi (OOD & kualitas gambar)
MIN_IMAGE_DIM = 64
BLUR_LAPLACIAN_THRESHOLD = 45.0
CONFIDENCE_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.15
MIN_GREEN_RATIO_ADVISORY = 0.05
