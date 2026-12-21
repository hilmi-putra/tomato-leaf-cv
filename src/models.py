"""Factory arsitektur pre-trained (ResNet50, EfficientNet-B0, MobileNetV3-Large) + freeze/unfreeze."""

from typing import Tuple

import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = ("resnet50", "efficientnet_b0", "mobilenet_v3_large")


def create_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Bangun arsitektur pre-trained dengan classifier head khusus & dropout."""
    name = model_name.lower()
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
    else:
        raise ValueError(f"Model '{model_name}' tidak didukung. Pilih dari: {SUPPORTED_MODELS}")

    return model


def get_head_module(model: nn.Module, model_name: str) -> nn.Module:
    name = model_name.lower()
    if name == "resnet50":
        return model.fc
    return model.classifier


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Kembalikan lapisan konvolusi terakhir untuk Grad-CAM."""
    name = model_name.lower()
    if name == "resnet50":
        return model.layer4[-1]
    if name in ("efficientnet_b0", "mobilenet_v3_large"):
        return model.features[-1]
    raise ValueError(f"Target layer Grad-CAM belum didefinisikan untuk '{model_name}'.")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Bekukan seluruh parameter backbone, sisakan classifier head trainable (Stage 1)."""
    for param in model.parameters():
        param.requires_grad = False
    for param in get_head_module(model, model_name).parameters():
        param.requires_grad = True


def unfreeze_for_finetuning(model: nn.Module, model_name: str, unfreeze_all: bool = False) -> Tuple[list, list]:
    """Buka blok terakhir (atau seluruh backbone) untuk Stage 2 fine-tuning.

    Returns:
        (backbone_params, head_params) untuk differential learning rate.
    """
    head = get_head_module(model, model_name)
    head_param_ids = {id(p) for p in head.parameters()}

    if unfreeze_all:
        for param in model.parameters():
            param.requires_grad = True
    else:
        name = model_name.lower()
        for param in model.parameters():
            param.requires_grad = False

        if name == "resnet50":
            for block in (model.layer3, model.layer4):
                for p in block.parameters():
                    p.requires_grad = True
        elif name == "efficientnet_b0":
            for block in model.features[-3:]:
                for p in block.parameters():
                    p.requires_grad = True
        elif name == "mobilenet_v3_large":
            for block in model.features[-4:]:
                for p in block.parameters():
                    p.requires_grad = True

        for p in head.parameters():
            p.requires_grad = True

    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids]
    head_params = [p for p in head.parameters() if p.requires_grad]
    return backbone_params, head_params


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
