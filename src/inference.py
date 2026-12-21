"""Pipeline inferensi aman dengan deteksi input buram, ukuran kecil, & risiko OOD."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from src.config import (
    BLUR_LAPLACIAN_THRESHOLD,
    CONFIDENCE_THRESHOLD,
    MARGIN_THRESHOLD,
    MIN_GREEN_RATIO_ADVISORY,
    MIN_IMAGE_DIM,
)
from src.dataset import build_transforms
from src.gradcam import GradCAM, overlay_cam_on_image
from src.models import create_model, get_gradcam_target_layer
from src.utils import assess_image_quality, get_device, pretty_label


@dataclass
class PredictionResult:
    ok: bool
    error_message: Optional[str] = None
    pred_label: Optional[str] = None
    pred_display: Optional[str] = None
    confidence: float = 0.0
    top2_margin: float = 0.0
    is_uncertain: bool = False
    warnings: List[str] = field(default_factory=list)
    probabilities: Dict[str, float] = field(default_factory=dict)
    quality: Dict[str, float] = field(default_factory=dict)
    gradcam_overlay: Optional[np.ndarray] = None


class SafeLeafClassifier:
    """Wrapper inferensi tahan error untuk input di luar dataset (OOD / corrupt / blur)."""

    def __init__(self, checkpoint_path: Path, device: Optional[torch.device] = None):
        self.device = device or get_device()
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.classes: List[str] = ckpt["classes"]
        self.image_size: int = ckpt.get("image_size", 224)
        dropout: float = ckpt.get("dropout", 0.3)

        self.model = create_model(
            self.model_name, num_classes=len(self.classes), pretrained=False, dropout=dropout
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        _, self.eval_tf = build_transforms(self.image_size)
        self.target_layer = get_gradcam_target_layer(self.model, self.model_name)

    def predict(
        self,
        pil_image: Image.Image,
        with_gradcam: bool = True,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        margin_threshold: float = MARGIN_THRESHOLD,
        alpha: float = 0.45,
    ) -> PredictionResult:
        try:
            rgb_pil = pil_image.convert("RGB")
        except Exception as exc:
            return PredictionResult(ok=False, error_message=f"Gagal membaca gambar sebagai RGB: {exc}")

        quality = assess_image_quality(rgb_pil)
        w, h = quality["width"], quality["height"]
        if min(w, h) < MIN_IMAGE_DIM:
            return PredictionResult(
                ok=False,
                error_message=f"Resolusi gambar terlalu kecil ({int(w)}x{int(h)} px). Minimal {MIN_IMAGE_DIM} px.",
                quality=quality,
            )

        warnings: List[str] = []
        if quality["blur_score"] < BLUR_LAPLACIAN_THRESHOLD:
            warnings.append(
                f"Gambar terdeteksi blur (Laplacian={quality['blur_score']:.1f} < {BLUR_LAPLACIAN_THRESHOLD:.0f})."
            )
        if quality["green_ratio"] < MIN_GREEN_RATIO_ADVISORY:
            warnings.append(
                "Proporsi piksel hijau/vegetasi sangat rendah — pastikan objek adalah daun tanaman."
            )

        tensor = self.eval_tf(rgb_pil).unsqueeze(0).to(self.device)
        cam_overlay = None

        if with_gradcam:
            cam_engine = GradCAM(self.model, self.target_layer)
            try:
                cam_map, top1_idx, probs_t = cam_engine.generate(tensor, target_class=None)
            finally:
                cam_engine.remove_hooks()
            probs = probs_t.numpy()
            cam_overlay = overlay_cam_on_image(np.array(rgb_pil), cam_map, alpha=alpha)
        else:
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                top1_idx = int(np.argmax(probs))

        order = np.argsort(probs)[::-1]
        top1_conf = float(probs[order[0]])
        top2_conf = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = top1_conf - top2_conf

        is_uncertain = (top1_conf < conf_threshold) or (margin < margin_threshold)
        if top1_conf < conf_threshold:
            warnings.append(
                f"Confidence rendah ({top1_conf:.1%} < {conf_threshold:.0%}). "
                "Citra kemungkinan di luar domain dataset (OOD) atau gejala belum jelas."
            )
        elif margin < margin_threshold:
            warnings.append(
                f"Selisih top-1 vs top-2 tipis ({margin:.1%} < {margin_threshold:.0%}). "
                "Kemiripan visual antar kelas tinggi — verifikasi manual disarankan."
            )

        prob_dict = {self.classes[i]: float(probs[i]) for i in order}
        pred_label = self.classes[top1_idx]
        return PredictionResult(
            ok=True,
            pred_label=pred_label,
            pred_display=pretty_label(pred_label),
            confidence=top1_conf,
            top2_margin=margin,
            is_uncertain=is_uncertain,
            warnings=warnings,
            probabilities=prob_dict,
            quality=quality,
            gradcam_overlay=cam_overlay,
        )
