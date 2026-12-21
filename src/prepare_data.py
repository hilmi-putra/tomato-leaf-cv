"""Persiapan dataset anti-data leakage: validasi korup, dedup exact+dHash, & stratified split."""

import argparse
from collections import Counter
from pathlib import Path
from typing import List, Optional

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import DEFAULT_SEED, MIN_IMAGE_DIM
from src.utils import compute_dhash, file_sha256, save_json, seed_everything

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_and_clean(
    raw_dir: Path,
    selected_classes: Optional[List[str]] = None,
    min_per_class: int = 500,
    max_per_class: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict]:
    """Scan folder kelas, buang file korup/terlalu kecil, & deduplikasi exact + dHash."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {raw_dir}")

    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()])
    if selected_classes:
        wanted = set(selected_classes)
        class_dirs = [d for d in class_dirs if d.name in wanted]

    records = []
    stats = {
        "corrupt_removed": 0,
        "too_small_removed": 0,
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "classes_skipped_below_min": {},
    }

    seen_sha = set()
    seen_dhash = set()

    for cls_dir in class_dirs:
        files = sorted([p for p in cls_dir.rglob("*") if p.suffix.lower() in VALID_EXTS])
        for fp in tqdm(files, desc=f"Validasi {cls_dir.name}", leave=False):
            try:
                with Image.open(fp) as img:
                    img.verify()
                with Image.open(fp) as img:
                    w, h = img.size
            except Exception:
                stats["corrupt_removed"] += 1
                continue

            if min(w, h) < MIN_IMAGE_DIM:
                stats["too_small_removed"] += 1
                continue

            sha = file_sha256(fp)
            if sha in seen_sha:
                stats["exact_duplicates_removed"] += 1
                continue
            seen_sha.add(sha)

            dh = compute_dhash(fp)
            if dh in seen_dhash:
                stats["near_duplicates_removed"] += 1
                continue
            seen_dhash.add(dh)

            records.append(
                {
                    "filepath": str(fp.resolve()),
                    "label": cls_dir.name,
                    "sha256": sha,
                    "dhash": dh,
                    "width": w,
                    "height": h,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("Tidak ada citra valid ditemukan. Periksa struktur folder data/raw/<kelas>/<img>.")

    # Filter kelas yang memenuhi batas minimum citra/kelas
    counts = df["label"].value_counts().to_dict()
    valid_classes = []
    for cls_name, cnt in sorted(counts.items()):
        if cnt >= min_per_class:
            valid_classes.append(cls_name)
        else:
            stats["classes_skipped_below_min"][cls_name] = int(cnt)

    if len(valid_classes) < 2:
        raise ValueError(
            f"Kelas valid (<2) setelah filter >= {min_per_class} citra/kelas. Ditemukan: {counts}"
        )

    df = df[df["label"].isin(valid_classes)].copy()

    # Opsional: batasi jumlah maksimum per kelas untuk menyeimbangkan kelas & mempercepat training Colab
    if max_per_class is not None:
        sampled = []
        for cls_name in valid_classes:
            sub = df[df["label"] == cls_name]
            if len(sub) > max_per_class:
                sub = sub.sample(n=max_per_class, random_state=seed)
            sampled.append(sub)
        df = pd.concat(sampled, ignore_index=True)

    df = df.sort_values(["label", "filepath"]).reset_index(drop=True)
    stats["final_class_counts"] = dict(sorted(Counter(df["label"]).items()))
    stats["total_clean_images"] = int(len(df))
    return df, stats


def split_anti_leakage(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split 70/15/15 dengan verifikasi ketat zero-overlap."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Jumlah train_ratio + val_ratio + test_ratio harus = 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label"],
        random_state=seed,
    )

    rel_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    # ASSERTION ANTI-LEAKAGE: tidak boleh ada filepath, sha256, atau dhash yang tumpang tindih
    splits = [("train", train_df), ("val", val_df), ("test", test_df)]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            n1, d1 = splits[i]
            n2, d2 = splits[j]
            for col in ("filepath", "sha256", "dhash"):
                overlap = set(d1[col]).intersection(set(d2[col]))
                assert len(overlap) == 0, (
                    f"DATA LEAKAGE terdeteksi antara {n1} dan {n2} pada kolom '{col}': {len(overlap)} duplikat!"
                )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bersihkan & split dataset tanpa data leakage.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Path folder dataset (berisi subfolder per kelas)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"), help="Folder output CSV split")
    parser.add_argument("--classes", nargs="*", default=None, help="Daftar nama folder kelas (opsional)")
    parser.add_argument("--min-per-class", type=int, default=500, help="Minimal citra valid per kelas")
    parser.add_argument("--max-per-class", type=int, default=None, help="Batas maks citra per kelas (opsional)")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df, stats = scan_and_clean(
        raw_dir=args.raw_dir,
        selected_classes=args.classes,
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    train_df, val_df, test_df = split_anti_leakage(
        df, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )

    classes = sorted(df["label"].unique().tolist())
    label_to_idx = {cls: i for i, cls in enumerate(classes)}

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part = part.copy()
        part["label_idx"] = part["label"].map(label_to_idx)
        part.to_csv(args.out_dir / f"{name}.csv", index=False)

    summary = {
        "seed": args.seed,
        "classes": classes,
        "label_to_idx": label_to_idx,
        "cleaning": stats,
        "splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "anti_leakage_verified": True,
    }
    save_json(summary, args.out_dir / "split_summary.json")

    print("=== SPLIT BERHASIL (ANTI-LEAKAGE TERVERIFIKASI) ===")
    print(f"Kelas ({len(classes)}): {classes}")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Dihapus -> korup: {stats['corrupt_removed']}, kecil: {stats['too_small_removed']}, "
          f"exact dup: {stats['exact_duplicates_removed']}, near dup (dHash): {stats['near_duplicates_removed']}")


if __name__ == "__main__":
    main()
