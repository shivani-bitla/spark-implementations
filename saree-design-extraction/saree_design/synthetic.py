"""Synthetic saree images with known structure, for tests and for trying the pipeline
without real photos. Nothing here comes from a real saree."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from saree_design.palette import colour_rgb

DEFAULT_BORDER = [
    {"kind": "line", "height": 8, "colour": "gold"},
    {"kind": "motif", "height": 70, "ground": "bottle green", "colour": "gold", "period": 40, "shape": "triangle"},
    {"kind": "line", "height": 6, "colour": "gold"},
    {"kind": "motif", "height": 40, "ground": "maroon", "colour": "gold", "period": 24, "shape": "circle"},
    {"kind": "line", "height": 8, "colour": "gold"},
]


def _noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _draw_shape(canvas: np.ndarray, shape: str, cx: int, top: int, height: int, size: int, colour) -> None:
    cy = top + height // 2
    half = max(2, size // 2)
    if shape == "triangle":  # temple-border tooth
        pts = np.array([[cx - half, top + height - 2], [cx + half, top + height - 2], [cx, top + 2]], np.int32)
        cv2.fillPoly(canvas, [pts], colour)
    elif shape == "diamond":
        pts = np.array([[cx, cy - half], [cx + half, cy], [cx, cy + half], [cx - half, cy]], np.int32)
        cv2.fillPoly(canvas, [pts], colour)
    else:  # a butta that fills most of the band height
        axes = (max(2, half), max(2, int(height * 0.38)))
        cv2.ellipse(canvas, (cx, cy), axes, 0, 0, 360, colour, -1)


def border_strip(bands=None, width: int = 800, noise: float = 3.0, seed: int = 0) -> np.ndarray:
    """An RGB border strip with bands stacked top to bottom."""
    bands = bands or DEFAULT_BORDER
    rng = np.random.default_rng(seed)
    height = sum(b["height"] for b in bands)
    canvas = np.zeros((height, width, 3), np.uint8)
    top = 0
    for band in bands:
        h = band["height"]
        if band["kind"] == "motif":
            canvas[top:top + h] = colour_rgb(band["ground"])
            period = band["period"]
            for cx in range(period // 2, width + period, period):
                _draw_shape(canvas, band.get("shape", "circle"), cx, top, h, int(period * 0.7), colour_rgb(band["colour"]))
        else:
            canvas[top:top + h] = colour_rgb(band["colour"])
        top += h
    return _noise(canvas, noise, rng)


def body_tile(repeat: str = "grid", width: int = 400, height: int = 400, spacing: int = 50,
              ground: str = "maroon", motif: str = "gold", radius: int = 7, noise: float = 3.0,
              seed: int = 0) -> np.ndarray:
    """A body panel with small buttis placed as grid, half_drop, half_brick, diagonal or scattered."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[:] = colour_rgb(ground)
    c = r = spacing
    points = []
    if repeat == "scattered":
        n = (width // c) * (height // r)
        points = [(int(x), int(y)) for x, y in zip(rng.integers(0, width, n), rng.integers(0, height, n))]
    else:
        for i in range(-2, width // c + 3):
            for j in range(-2, height // r + 3):
                x, y = i * c, j * r
                if repeat == "half_drop" and i % 2:
                    y += r // 2
                elif repeat == "half_brick" and j % 2:
                    x += c // 2
                elif repeat == "diagonal":
                    x += (j * c) // 3
                points.append((x, y))
    for x, y in points:
        cv2.circle(canvas, (x, y), radius, colour_rgb(motif), -1)
    return _noise(canvas, noise, rng)


def folded_photo(border=None, width: int = 800, angle: float = 0.0, seed: int = 0) -> tuple[np.ndarray, tuple[int, int]]:
    """A folded saree photo: background, body panel, border strip, body panel.
    Returns the image and the border strip's row range (before rotation)."""
    from saree_design.bands import rotate

    strip = border_strip(border, width=width, seed=seed)
    body_a = body_tile("half_drop", width=width, height=260, seed=seed + 1)
    body_b = body_tile("half_drop", width=width, height=260, seed=seed + 2)
    background = np.zeros((50, width, 3), np.uint8)
    background[:] = colour_rgb("beige")
    background = _noise(background, 3.0, np.random.default_rng(seed + 3))
    image = np.vstack([background, body_a, strip, body_b])
    strip_rows = (50 + 260, 50 + 260 + strip.shape[0])
    if angle:
        image = rotate(image, angle)
    return image, strip_rows


SAMPLE_PALETTES = [
    {"ground": "bottle green", "colour": "gold", "body": "maroon"},
    {"ground": "maroon", "colour": "gold", "body": "mustard"},
    {"ground": "navy", "colour": "silver", "body": "rani pink"},
    {"ground": "bottle green", "colour": "gold", "body": "maroon"},
    {"ground": "black", "colour": "gold", "body": "red"},
    {"ground": "maroon", "colour": "gold", "body": "bottle green"},
]


def write_sample_folder(out_dir: str | Path, n: int = 12, seed: int = 0) -> list[Path]:
    """Write n synthetic 'folded saree' JPEGs plus one exact duplicate.

    Synthetic stripe images all look alike to perceptual hashes, so near-duplicate
    detection is tested with crafted hashes (tests/test_dedupe.py), not with these files."""
    from PIL import Image

    out = Path(out_dir)
    (out / "phone").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths, truth = [], {}
    for i in range(n):
        pal = SAMPLE_PALETTES[i % len(SAMPLE_PALETTES)]
        period = int(rng.choice([24, 32, 40, 48]))
        border = [
            {"kind": "line", "height": 8, "colour": pal["colour"]},
            {"kind": "motif", "height": int(rng.integers(50, 80)), "ground": pal["ground"], "colour": pal["colour"],
             "period": period, "shape": str(rng.choice(["triangle", "diamond", "circle"]))},
            {"kind": "line", "height": 6, "colour": pal["colour"]},
        ]
        if i % 2:
            border.insert(2, {"kind": "motif", "height": 36, "ground": pal["ground"], "colour": pal["colour"],
                              "period": 20, "shape": "circle"})
        strip = border_strip(border, seed=seed + i)
        layout, spacing = str(rng.choice(["grid", "half_drop", "half_brick"])), int(rng.choice([40, 50, 60]))
        body = [body_tile(layout, width=800, height=260, ground=pal["body"], motif=pal["colour"],
                          spacing=spacing, seed=seed + i + k) for k in (1, 2)]
        image = np.vstack([body[0], strip, body[1]])
        sub = out / ("phone" if i % 4 == 0 else "")
        path = sub / f"IMG_{1000 + i}.jpg"
        Image.fromarray(image).save(path, quality=92)
        paths.append(path)
        truth[path.relative_to(out).as_posix()] = {
            "body_layout": layout, "body_spacing": spacing, "body_colour": pal["body"],
            "border": [{k: v for k, v in b.items()} for b in border],
        }
    # An exact copy, as phones and backups often create.
    shutil.copyfile(paths[0], out / "IMG_1000 (1).jpg")
    (out.parent / f"{out.name}_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return paths
