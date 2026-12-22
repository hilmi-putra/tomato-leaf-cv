"""Download the public PlantVillage archive and prepare the six tomato classes."""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile

from src.config import RECOMMENDED_CLASSES

URL = "https://www.kaggle.com/api/v1/datasets/download/emmarex/plantdisease"
RAW = Path("data/raw")
ARCHIVE = RAW / "plantdisease.zip"
SPLITS = Path("data/splits")


def normalize(name):
    return re.sub("_+", "_", name.lower())


def extract(archive, dest):
    classes = {normalize(name): name for name in RECOMMENDED_CLASSES}
    counts = Counter()
    with ZipFile(archive) as source:
        for item in source.infolist():
            path = PurePosixPath(item.filename)
            label = classes.get(normalize(path.parent.name))
            if not label or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if any(c in path.name for c in (":", "\\", "\0")) or item.file_size > 16_000_000:
                raise ValueError(f"Unexpected image entry: {path}")
            out = dest / label / path.name
            data = source.read(item)
            if out.exists():
                if out.read_bytes() != data:
                    raise FileExistsError(f"Different image already exists: {out}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as target:
                target.write(data)
            counts[label] += 1
    print("New images:", dict(counts), flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        partial = ARCHIVE.with_suffix(".zip.part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(partial), URL], check=True)
        if not is_zipfile(partial):
            raise ValueError("Kaggle did not return a ZIP archive. Check the download and retry.")
        partial.rename(ARCHIVE)
    extract(ARCHIVE, RAW)
    subprocess.run([
        sys.executable, "-m", "src.prepare_data", "--raw-dir", str(RAW),
        "--out-dir", str(SPLITS), "--classes", *RECOMMENDED_CLASSES,
        "--min-per-class", "500", "--max-per-class", "1000", "--seed", "42",
    ], check=True)
    summary = json.loads((SPLITS / "split_summary.json").read_text(encoding="utf-8"))
    if set(summary["classes"]) != set(RECOMMENDED_CLASSES):
        raise ValueError("Not all six classes passed cleaning. Check the archive and split summary.")


if __name__ == "__main__":
    main()
