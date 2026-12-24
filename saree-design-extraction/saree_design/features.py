"""Step 1: per-image features, written to Parquet in chunks.

Runs in plain Python (one process): it only reads files and computes cheap features.
It is resumable: images already present in the output are skipped, so a dropped Colab
session can simply run it again.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

from saree_design.parts import done_ids

try:  # HEIC photos from iPhones
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - optional dependency
    pass

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_DATETIME = 306

COLUMNS = ["image_id", "path", "source", "licence", "file_size", "sha256", "phash", "width", "height",
           "taken_at", "blur_score", "brightness", "error"]


def iter_images(root: str | Path) -> list[Path]:
    """Image files under root (recursive), as paths relative to root, sorted."""
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
             and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    return sorted(p.relative_to(root) for p in files)


def image_id_for(relative_path: str | Path, source: str) -> str:
    """Stable id from source and relative path (not content, so duplicates keep distinct ids)."""
    return hashlib.sha1(f"{source}:{Path(relative_path).as_posix()}".encode()).hexdigest()[:16]


def load_rgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Load an image as RGB uint8, applying the EXIF orientation."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max_side and max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        return np.asarray(img)


def _signed64(value: int) -> int:
    return value - (1 << 64) if value >= (1 << 63) else value


def _taken_at(img: Image.Image) -> str | None:
    exif = img.getexif()
    raw = exif.get_ifd(ExifTags.IFD.Exif).get(_EXIF_DATETIME_ORIGINAL) or exif.get(_EXIF_DATETIME)
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None


def image_features(root: str | Path, relative_path: str | Path, source: str = "personal",
                   licence: str = "private") -> dict:
    """Features of one image. Errors are recorded in the row instead of raised."""
    path = Path(root) / relative_path
    row = dict.fromkeys(COLUMNS)
    row.update(image_id=image_id_for(relative_path, source), path=Path(relative_path).as_posix(),
               source=source, licence=licence)
    try:
        data = path.read_bytes()
        row["file_size"] = len(data)
        row["sha256"] = hashlib.sha256(data).hexdigest()
        with Image.open(path) as img:
            row["taken_at"] = _taken_at(img)
            img = ImageOps.exif_transpose(img).convert("RGB")
            row["width"], row["height"] = img.size
            row["phash"] = _signed64(int(str(imagehash.phash(img)), 16))
            small = img.copy()
            small.thumbnail((1024, 1024))
        gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
        row["blur_score"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        row["brightness"] = float(gray.mean())
    except Exception as exc:  # unreadable or truncated file
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("file_size", "phash", "width", "height"):
        df[col] = df[col].astype("Int64")
    for col in ("blur_score", "brightness"):
        df[col] = df[col].astype("float64")
    for col in ("image_id", "path", "source", "licence", "sha256", "taken_at", "error"):
        df[col] = df[col].astype("string")
    return df


def extract_features(input_dir: str | Path, out_dir: str | Path, source: str = "personal",
                     licence: str = "private", chunk_size: int = 500, progress: bool = True) -> int:
    """Write features for every new image under input_dir to out_dir/part-NNNNN.parquet.
    Returns the number of images processed in this run."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    todo = [p for p in iter_images(input_dir) if image_id_for(p, source) not in done]
    next_part = len(list(out.glob("part-*.parquet")))
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start:start + chunk_size]
        rows = [image_features(input_dir, p, source, licence) for p in chunk]
        _frame(rows).to_parquet(out / f"part-{next_part:05d}.parquet", index=False)
        next_part += 1
        if progress:
            print(f"features: {start + len(chunk)}/{len(todo)} new images")
    return len(todo)
