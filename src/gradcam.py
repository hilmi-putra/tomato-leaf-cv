"""Implementasi Grad-CAM berbasis PyTorch hook (tanpa dependensi eksternal tambahan)."""

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Menghitung heatmap Grad-CAM pada lapisan konvolusi target."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Hitung heatmap Grad-CAM ternormalisasi [0, 1] untuk satu citra (batch size = 1)."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError("input_tensor harus berbentuk (1, C, H, W).")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Pastikan gradien tetap mengalir walau beberapa layer backbone dibekukan
        with torch.enable_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)
            if target_class is None:
                target_class = int(probs.argmax(dim=1).item())
            score = logits[0, target_class]
            score.backward()

        if was_training:
            self.model.train()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hook Grad-CAM gagal menangkap aktivasi atau gradien.")

        # Global Average Pooling gradien -> bobot tiap channel feature map
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)

        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, target_class, probs[0].detach().cpu()


def overlay_cam_on_image(
    rgb_image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Gabungkan citra RGB asli (uint8) dengan heatmap JET OpenCV."""
    h, w = rgb_image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * np.clip(cam_resized, 0.0, 1.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_image, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return blended
