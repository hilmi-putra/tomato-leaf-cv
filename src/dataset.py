"""PyTorch Dataset dan pipeline augmentasi relevan untuk citra daun."""

from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def build_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Augmentasi hanya pada train; val/test deterministik tanpa random transform."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), value="random"),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class LeafImageDataset(Dataset):
    """Dataset pembaca CSV hasil prepare_data.py dengan konversi RGB aman."""

    def __init__(self, csv_path: Path, transform: Optional[Callable] = None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        required = {"filepath", "label", "label_idx"}
        if not required.issubset(self.df.columns):
            raise ValueError(f"CSV {csv_path} wajib memiliki kolom {required}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        label_idx = int(row["label_idx"])

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label_idx, img_path
