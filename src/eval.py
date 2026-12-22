"""Evaluasi lengkap pada test set: Macro/Weighted F1, Confusion Matrix, CSV, & Error Analysis Grad-CAM."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import LeafImageDataset, build_transforms
from src.gradcam import GradCAM, overlay_cam_on_image
from src.models import create_model, get_gradcam_target_layer
from src.utils import get_device, pretty_label, save_json


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path, normalize: bool = True) -> None:
    short_names = [pretty_label(c).replace("Tomato — ", "") for c in classes]
    if normalize:
        data = cm.astype(np.float64)
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums != 0)
        fmt = ".2f"
        title = "Normalized Confusion Matrix (Test Set)"
    else:
        data = cm.astype(np.int64, copy=False)
        fmt = "d"
        title = "Confusion Matrix (Counts — Test Set)"

    fig, ax = plt.subplots(figsize=(max(7, len(classes) * 1.2), max(6, len(classes) * 1.0)))
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_error_analysis_grid(
    error_df: pd.DataFrame,
    model: torch.nn.Module,
    model_name: str,
    eval_tf,
    classes: list[str],
    device: torch.device,
    out_dir: Path,
    max_samples: int = 8,
) -> None:
    """Visualisasikan kasus salah prediksi paling yakin beserta Grad-CAM-nya."""
    if error_df.empty:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    top_errors = error_df.sort_values("confidence", ascending=False).head(max_samples)
    cam_engine = GradCAM(model, get_gradcam_target_layer(model, model_name))

    n = len(top_errors)
    fig, axes = plt.subplots(n, 2, figsize=(8, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for row_idx, (_, rec) in enumerate(top_errors.iterrows()):
            with Image.open(rec["filepath"]) as img:
                rgb_pil = img.convert("RGB")
                rgb_np = np.array(rgb_pil)
                tensor = eval_tf(rgb_pil).unsqueeze(0).to(device)

            pred_idx = classes.index(rec["pred_label"])
            cam_map, _, _ = cam_engine.generate(tensor, target_class=pred_idx)
            overlay = overlay_cam_on_image(rgb_np, cam_map, alpha=0.45)

            true_short = pretty_label(rec["true_label"]).replace("Tomato — ", "")
            pred_short = pretty_label(rec["pred_label"]).replace("Tomato — ", "")

            axes[row_idx, 0].imshow(rgb_np)
            axes[row_idx, 0].set_title(f"True: {true_short}", fontsize=9)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(overlay)
            axes[row_idx, 1].set_title(f"Pred: {pred_short} ({rec['confidence']:.1%})", fontsize=9)
            axes[row_idx, 1].axis("off")
    finally:
        cam_engine.remove_hooks()

    plt.tight_layout()
    fig.savefig(out_dir / "top_errors_gradcam.png", dpi=150)
    plt.close(fig)
    error_df.to_csv(out_dir / "misclassified_samples.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi checkpoint pada held-out test set.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-error-vis", type=int, default=8)
    args = parser.parse_args()

    device = get_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    classes = ckpt["classes"]
    image_size = ckpt.get("image_size", 224)
    dropout = ckpt.get("dropout", 0.3)

    model = create_model(model_name, num_classes=len(classes), pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, eval_tf = build_transforms(image_size)
    test_ds = LeafImageDataset(args.test_csv, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    rows = []
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels, paths in tqdm(test_loader, desc="Evaluasi Test Set"):
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            labels_np = labels.numpy()

            for i in range(len(labels_np)):
                p = probs[i]
                order = np.argsort(p)[::-1]
                top1, top2 = int(order[0]), int(order[1])
                true_i = int(labels_np[i])

                y_true.append(true_i)
                y_pred.append(top1)
                rows.append(
                    {
                        "filepath": paths[i],
                        "true_label": classes[true_i],
                        "pred_label": classes[top1],
                        "confidence": round(float(p[top1]), 5),
                        "top2_label": classes[top2],
                        "top2_conf": round(float(p[top2]), 5),
                        "margin": round(float(p[top1] - p[top2]), 5),
                        "is_correct": int(true_i == top1),
                    }
                )

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(args.out_dir / "test_predictions.csv", index=False)

    metrics = {
        "model_name": model_name,
        "checkpoint": str(args.checkpoint),
        "num_test_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "error_count": int((pred_df["is_correct"] == 0).sum()),
        "classification_report": classification_report(
            y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
        ),
    }
    save_json(metrics, args.out_dir / "metrics.json")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, args.out_dir / "confusion_matrix.png", normalize=True)
    plot_confusion_matrix(cm, classes, args.out_dir / "confusion_matrix_counts.png", normalize=False)

    error_df = pred_df[pred_df["is_correct"] == 0].copy()
    export_error_analysis_grid(
        error_df, model, model_name, eval_tf, classes, device, args.out_dir / "error_analysis", args.max_error_vis
    )

    print("=== HASIL EVALUASI TEST SET ===")
    print(f"Accuracy      : {metrics['accuracy']:.4f}")
    print(f"Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"Weighted F1   : {metrics['weighted_f1']:.4f}")
    print(f"Salah Prediksi: {metrics['error_count']} / {metrics['num_test_samples']}")
    print(f"Tersimpan di  : {args.out_dir}")


if __name__ == "__main__":
    main()
