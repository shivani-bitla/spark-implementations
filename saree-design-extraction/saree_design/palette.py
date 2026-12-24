"""Colour helpers: dominant colours of an image region and human-readable colour names.

All images in this package are RGB uint8 numpy arrays (H, W, 3).
"""

from __future__ import annotations

import cv2
import numpy as np

# A small palette of colour names used for sarees. Values are approximate sRGB.
# A larger table (e.g. the XKCD colour survey) can replace this one; only names and RGB are needed.
NAMED_COLOURS: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 20),
    "charcoal": (60, 60, 60),
    "grey": (128, 128, 128),
    "silver": (192, 192, 192),
    "white": (245, 245, 245),
    "ivory": (240, 234, 214),
    "cream": (238, 220, 180),
    "beige": (210, 190, 150),
    "antique gold": (170, 135, 65),
    "gold": (212, 175, 55),
    "mustard": (225, 173, 1),
    "yellow": (245, 215, 40),
    "orange": (240, 120, 20),
    "rust": (183, 65, 14),
    "peach": (250, 180, 140),
    "red": (200, 25, 35),
    "maroon": (128, 0, 0),
    "wine": (114, 47, 55),
    "rani pink": (225, 30, 120),
    "pink": (240, 150, 180),
    "magenta": (190, 30, 160),
    "purple": (110, 40, 130),
    "lavender": (180, 160, 220),
    "navy": (20, 30, 90),
    "royal blue": (50, 80, 200),
    "sky blue": (130, 190, 235),
    "peacock blue": (0, 90, 130),
    "teal": (0, 128, 128),
    "bottle green": (0, 90, 60),
    "parrot green": (90, 180, 50),
    "olive": (110, 110, 30),
    "brown": (100, 60, 30),
    "coffee": (75, 50, 35),
}

_NAMES = list(NAMED_COLOURS)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an (..., 3) uint8 RGB array to float32 CIELAB (L 0-100, a/b about -128..127)."""
    arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    return lab.reshape(np.asarray(rgb).shape[:-1] + (3,))


_NAMED_LAB = rgb_to_lab(np.array([NAMED_COLOURS[n] for n in _NAMES], dtype=np.uint8))


def name_colour(rgb) -> str:
    """The nearest named colour, by Euclidean distance in CIELAB (delta E 1976)."""
    lab = rgb_to_lab(np.array([rgb], dtype=np.uint8))[0]
    return _NAMES[int(np.argmin(np.linalg.norm(_NAMED_LAB - lab, axis=1)))]


def to_hex(rgb) -> str:
    r, g, b = (int(round(v)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def colour_rgb(name_or_hex: str) -> tuple[int, int, int]:
    """RGB for a colour name from NAMED_COLOURS or a #rrggbb string."""
    if name_or_hex.startswith("#"):
        return hex_to_rgb(name_or_hex)
    return NAMED_COLOURS.get(name_or_hex, (128, 128, 128))


def dominant_colours(image: np.ndarray, k: int = 3, sample: int = 6000, seed: int = 0) -> list[dict]:
    """The k dominant colours of an RGB image region, largest share first.

    Pixels are clustered with k-means in CIELAB, so clusters match perceived colour.
    Clusters that map to the same colour name are merged.
    Returns a list of {"name", "hex", "share"}.
    """
    pixels = np.asarray(image, dtype=np.uint8).reshape(-1, 3)
    if len(pixels) == 0:
        return []
    rng = np.random.default_rng(seed)
    if len(pixels) > sample:
        pixels = pixels[rng.choice(len(pixels), sample, replace=False)]
    k = max(1, min(k, len(np.unique(pixels, axis=0))))
    lab = rgb_to_lab(pixels).astype(np.float32)

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, _ = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    merged: dict[str, dict] = {}
    for cluster in range(k):
        members = pixels[labels == cluster]
        if len(members) == 0:
            continue
        mean_rgb = members.mean(axis=0)
        name = name_colour(mean_rgb)
        entry = merged.setdefault(name, {"name": name, "rgb_sum": np.zeros(3), "count": 0})
        entry["rgb_sum"] += members.sum(axis=0)
        entry["count"] += len(members)

    total = sum(e["count"] for e in merged.values())
    result = [
        {"name": e["name"], "hex": to_hex(e["rgb_sum"] / e["count"]), "share": round(e["count"] / total, 3)}
        for e in merged.values()
    ]
    return sorted(result, key=lambda c: -c["share"])
