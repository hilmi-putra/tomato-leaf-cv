"""Skrip pelatihan 2-tahap (layer freezing -> fine-tuning) yang reproducible dan hemat GPU."""

import argparse
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import DEFAULT_IMAGE_SIZE, DEFAULT_SEED
from src.dataset import LeafImageDataset, build_transforms
from src.models import (
    SUPPORTED_MODELS,
    count_parameters,
    create_model,
    freeze_backbone,
    get_head_module,
    unfreeze_for_finetuning,
)
from src.utils import get_device, load_json, save_json, seed_everything


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    scaler=None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    use_amp = is_train and device.type == "cuda"

    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    pbar = tqdm(loader, desc="Train" if is_train else "Val  ", leave=False)
    for images, labels, _ in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return {"loss": avg_loss, "acc": float(acc), "macro_f1": float(macro_f1)}


def plot_history(history: List[dict], out_path: Path, title: str) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_f1"], label="Train Macro F1", marker="o", markersize=3)
    axes[1].plot(df["epoch"], df["val_f1"], label="Val Macro F1", marker="o", markersize=3)
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc", linestyle="--", alpha=0.8)
    axes[1].set_title(f"{title} — Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # Tandai transisi Stage 1 -> Stage 2
    s2 = df[df["stage"] == "fine_tune"]
    if not s2.empty:
        boundary = s2["epoch"].iloc[0] - 0.5
        for ax in axes:
            ax.axvline(boundary, color="gray", linestyle=":", label="Unfreeze")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_class_weights(train_csv: Path, num_classes: int, device: torch.device) -> torch.Tensor:
    df = pd.read_csv(train_csv)
    counts = np.bincount(df["label_idx"].to_numpy(), minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * num_classes, 1.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Training 2-tahap PyTorch untuk Opsi A.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=SUPPORTED_MODELS)
    parser.add_argument("--run-name", type=str, default="effnetb0_exp1")
    parser.add_argument("--out-root", type=Path, default=Path("outputs"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs-freeze", type=int, default=5, help="Epoch Stage 1 (backbone beku)")
    parser.add_argument("--epochs-ft", type=int, default=15, help="Epoch Stage 2 (fine-tuning)")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--unfreeze-all", action="store_true", help="Unfreeze seluruh layer di Stage 2")
    parser.add_argument("--use-class-weights", action="store_true", help="Gunakan class-weighted CE loss")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (Stage 2)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    run_dir = args.out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = load_json(args.splits_dir / "split_summary.json")
    classes = summary["classes"]
    num_classes = len(classes)

    train_tf, eval_tf = build_transforms(args.image_size)
    train_ds = LeafImageDataset(args.splits_dir / "train.csv", transform=train_tf)
    val_ds = LeafImageDataset(args.splits_dir / "val.csv", transform=eval_tf)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )

    model = create_model(args.model, num_classes=num_classes, pretrained=True, dropout=args.dropout).to(device)
    class_weights = (
        compute_class_weights(args.splits_dir / "train.csv", num_classes, device)
        if args.use_class_weights
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    history: List[dict] = []
    best_val_f1 = -1.0
    best_epoch = -1
    global_epoch = 0
    start_time = time.time()

    print(f"=== RUN: {args.run_name} | Model: {args.model} | Device: {device} | Classes: {num_classes} ===")

    # ---- STAGE 1: LAYER FREEZING (warm-up classifier head) ----
    if args.epochs_freeze > 0:
        freeze_backbone(model, args.model)
        total_p, train_p = count_parameters(model)
        print(f"[Stage 1 - Freeze] Trainable params: {train_p:,} / {total_p:,}")

        optimizer = torch.optim.AdamW(
            get_head_module(model, args.model).parameters(),
            lr=args.lr_head,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_freeze)

        for _ in range(args.epochs_freeze):
            global_epoch += 1
            tr = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler)
            va = run_epoch(model, val_loader, criterion, device)
            scheduler.step()

            row = {
                "epoch": global_epoch,
                "stage": "freeze",
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "train_f1": tr["macro_f1"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_f1": va["macro_f1"],
            }
            history.append(row)
            print(
                f"Epoch {global_epoch:02d} [Freeze] | "
                f"Tr Loss {tr['loss']:.4f} F1 {tr['macro_f1']:.4f} | "
                f"Val Loss {va['loss']:.4f} Acc {va['acc']:.4f} F1 {va['macro_f1']:.4f}"
            )
            if va["macro_f1"] > best_val_f1:
                best_val_f1 = va["macro_f1"]
                best_epoch = global_epoch
                torch.save(
                    {
                        "model_name": args.model,
                        "model_state_dict": model.state_dict(),
                        "classes": classes,
                        "image_size": args.image_size,
                        "dropout": args.dropout,
                        "best_val_f1": best_val_f1,
                        "best_epoch": best_epoch,
                        "args": vars(args),
                    },
                    run_dir / "best_model.pt",
                )

    # ---- STAGE 2: FINE-TUNING (differential learning rate) ----
    if args.epochs_ft > 0:
        backbone_params, head_params = unfreeze_for_finetuning(
            model, args.model, unfreeze_all=args.unfreeze_all
        )
        total_p, train_p = count_parameters(model)
        print(f"[Stage 2 - Fine-Tune] Trainable params: {train_p:,} / {total_p:,}")

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr_backbone},
                {"params": head_params, "lr": args.lr_head * 0.3},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_ft)
        no_improve = 0

        for _ in range(args.epochs_ft):
            global_epoch += 1
            tr = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler)
            va = run_epoch(model, val_loader, criterion, device)
            scheduler.step()

            row = {
                "epoch": global_epoch,
                "stage": "fine_tune",
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "train_f1": tr["macro_f1"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_f1": va["macro_f1"],
            }
            history.append(row)
            print(
                f"Epoch {global_epoch:02d} [FT]     | "
                f"Tr Loss {tr['loss']:.4f} F1 {tr['macro_f1']:.4f} | "
                f"Val Loss {va['loss']:.4f} Acc {va['acc']:.4f} F1 {va['macro_f1']:.4f}"
            )
            if va["macro_f1"] > best_val_f1:
                best_val_f1 = va["macro_f1"]
                best_epoch = global_epoch
                no_improve = 0
                torch.save(
                    {
                        "model_name": args.model,
                        "model_state_dict": model.state_dict(),
                        "classes": classes,
                        "image_size": args.image_size,
                        "dropout": args.dropout,
                        "best_val_f1": best_val_f1,
                        "best_epoch": best_epoch,
                        "args": vars(args),
                    },
                    run_dir / "best_model.pt",
                )
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping aktif di epoch {global_epoch} (patience={args.patience}).")
                    break

    elapsed_sec = time.time() - start_time
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    plot_history(history, run_dir / "training_curves.png", args.run_name)

    run_meta = {
        "run_name": args.run_name,
        "model": args.model,
        "best_val_macro_f1": float(best_val_f1),
        "best_epoch": int(best_epoch),
        "elapsed_seconds": round(elapsed_sec, 2),
        "device": str(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    save_json(run_meta, run_dir / "run_summary.json")
    print(f"Selesai dalam {elapsed_sec:.1f}s | Best Val Macro F1: {best_val_f1:.4f} (epoch {best_epoch})")


if __name__ == "__main__":
    main()
