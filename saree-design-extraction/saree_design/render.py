"""Render design specs as swatches, and make new specs by recombining and recolouring.

This is the rule-based first version of generation: new designs come from existing layers
(a border from one saree, a body layout from another, a mined colour combination).
Generating new motif artwork with an image model comes later.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from saree_design.palette import colour_rgb, rgb_to_lab
from saree_design.synthetic import body_tile


def _load_tile(tiles_dir: Path | None, name: str | None) -> np.ndarray | None:
    if not tiles_dir or not name:
        return None
    path = Path(tiles_dir) / name
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert("RGB"))


def recolour_tile(tile: np.ndarray, old: list[str], new: list[str]) -> np.ndarray:
    """Swap colours in a tile: each pixel is assigned to the nearest old colour (CIELAB) and
    shifted by (new - old), which keeps the shading inside each colour region."""
    old_rgb = np.array([colour_rgb(c) for c in old], float)
    new_rgb = np.array([colour_rgb(c) for c in new], float)
    labels = np.argmin(np.linalg.norm(rgb_to_lab(tile)[:, :, None, :]
                                      - rgb_to_lab(old_rgb.astype(np.uint8))[None, None], axis=-1), axis=-1)
    shifted = tile.astype(float) + (new_rgb - old_rgb)[labels]
    return np.clip(shifted, 0, 255).astype(np.uint8)


def render_border(spec: dict, width: int = 800, height: int = 160, tiles_dir: str | Path | None = None) -> np.ndarray:
    bands = spec["layers"]["border"]["bands"]
    canvas = np.zeros((height, width, 3), np.uint8)
    heights = np.maximum(1, np.round(np.array([b["width_ratio"] for b in bands]) * height)).astype(int)
    heights[-1] = max(1, height - heights[:-1].sum())
    top = 0
    for band, h in zip(bands, heights):
        colour = colour_rgb(band.get("colour") or "grey")
        canvas[top:top + h] = colour
        if band["kind"] == "motif":
            tile = _load_tile(tiles_dir, band.get("tile"))
            if tile is not None:
                if band.get("recolour"):
                    tile = recolour_tile(tile, *band["recolour"])
                tw = max(1, int(round(tile.shape[1] * h / tile.shape[0])))
                tile = cv2.resize(tile, (tw, h), interpolation=cv2.INTER_AREA)
                reps = int(np.ceil(width / tw))
                canvas[top:top + h] = np.tile(tile, (1, reps, 1))[:, :width]
            else:
                period = max(4, int(round((band.get("period_ratio") or 0.25) * height)))
                accent = colour_rgb(band.get("accent") or "gold")
                for cx in range(period // 2, width, period):
                    cv2.circle(canvas, (cx, top + h // 2), max(1, min(h // 3, period // 3)), accent, -1)
        top += h
    return canvas


def render_body(spec: dict, width: int = 800, height: int = 240) -> np.ndarray:
    body = spec["layers"].get("body") or {}
    repeat = body.get("repeat_type") or "scattered"
    period_x = body.get("period_x") or 0.1
    spacing = int(np.clip(period_x * width / (2 if repeat == "half_drop" else 1), 12, width // 2))
    return body_tile(repeat, width=width, height=height, spacing=spacing,
                     ground=body.get("ground") or "grey", motif=body.get("motif_colour") or "gold",
                     radius=max(2, spacing // 8), noise=0.0)


def render_design(spec: dict, tiles_dir: str | Path | None = None, width: int = 800) -> np.ndarray:
    """Body panel above its border, as in a folded saree."""
    return np.vstack([render_body(spec, width), render_border(spec, width, tiles_dir=tiles_dir)])


def save_swatch(spec: dict, out_path: str | Path, tiles_dir: str | Path | None = None) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_design(spec, tiles_dir)).save(out)
    return out


def recolour(spec: dict, mapping: dict[str, str]) -> dict:
    """A copy of the spec with colours replaced (e.g. {"maroon": "navy", "gold": "silver"})."""
    new = copy.deepcopy(spec)
    swap = lambda c: mapping.get(c, c) if c else c  # noqa: E731
    pal = new["palette"]
    pal["ground"] = swap(pal.get("ground"))
    pal["zari"] = swap(pal.get("zari"))
    pal["border"] = [swap(c) for c in pal.get("border") or []]
    body = new["layers"].get("body")
    if body:
        body["ground"], body["motif_colour"] = swap(body.get("ground")), swap(body.get("motif_colour"))
    for band in new["layers"]["border"]["bands"]:
        old = [c for c in (band.get("colour"), band.get("accent")) if c]
        band["colour"], band["accent"] = swap(band.get("colour")), swap(band.get("accent"))
        if band.get("tile") and old:
            band["recolour"] = (old, [swap(c) for c in old])
    new["design"] = f"{spec['design']}_recoloured"
    return new


def combine(border_from: dict, body_from: dict, name: str | None = None) -> dict:
    """A new spec with the border of one design and the body layout of another."""
    new = copy.deepcopy(border_from)
    new["layers"]["body"] = copy.deepcopy(body_from["layers"].get("body"))
    new["palette"]["ground"] = (new["layers"]["body"] or {}).get("ground")
    new["design"] = name or f"{border_from['design']}+{body_from['design']}"
    new["source"], new["licence"] = "generated", None
    return new


def load_specs(path: str | Path) -> list[dict]:
    """Read the design_specs table (Parquet with a JSON `spec` column)."""
    import pandas as pd

    return [json.loads(s) for s in pd.read_parquet(path, columns=["spec"])["spec"]]
