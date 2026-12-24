"""Body placement: find the repeat lattice of buttis on a body panel and name the layout.

The 2D autocorrelation of a repeating pattern has peaks at every lattice vector. The two
shortest independent peak vectors form the lattice basis, and their shape gives the layout:

    grid        (c, 0) and (0, r)
    half_drop   (0, r) and (c, r/2)    alternate columns dropped by half a repeat
    half_brick  (c, 0) and (c/2, r)    alternate rows shifted by half a repeat
    diagonal    any other lattice
    scattered   no clear lattice
"""

from __future__ import annotations

import cv2
import numpy as np

from saree_design.palette import dominant_colours, rgb_to_lab

PEAK_THRESHOLD = 0.3


def autocorrelation_2d(image: np.ndarray) -> np.ndarray:
    """Normalised, overlap-corrected 2D autocorrelation, centred at (h, w), summed over the
    three CIELAB channels (so motifs that differ from the ground only in hue still count)."""
    lab = rgb_to_lab(image).astype(np.float64)
    h, w = lab.shape[:2]
    ac = np.zeros((2 * h, 2 * w))
    for c in range(3):
        signal = lab[:, :, c] - lab[:, :, c].mean()
        spectrum = np.fft.rfft2(signal, s=(2 * h, 2 * w))
        ac += np.fft.fftshift(np.fft.irfft2(np.abs(spectrum) ** 2, s=(2 * h, 2 * w)))
    ones = np.fft.rfft2(np.ones((h, w)), s=(2 * h, 2 * w))
    overlap = np.fft.fftshift(np.fft.irfft2(np.abs(ones) ** 2, s=(2 * h, 2 * w)))
    ac = ac / np.maximum(overlap, 1.0)
    centre = ac[h, w]
    return ac / centre if centre > 1e-9 else np.zeros_like(ac)


def lattice_peaks(ac: np.ndarray, min_dist: int = 6, threshold: float = PEAK_THRESHOLD) -> list[tuple[int, int, float]]:
    """Peaks (dx, dy, value) in the upper half plane, within half the image size."""
    H, W = ac.shape
    h, w = H // 2, W // 2
    ac32 = ac.astype(np.float32)
    dilated = cv2.dilate(ac32, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero((ac32 >= dilated) & (ac32 >= threshold))
    peaks = []
    for y, x in zip(ys, xs):
        dx, dy = int(x - w), int(y - h)
        if abs(dx) > w // 2 or abs(dy) > h // 2:
            continue
        if dy < 0 or (dy == 0 and dx <= 0):      # keep one of each +/- pair
            continue
        if dx * dx + dy * dy < min_dist * min_dist:
            continue
        peaks.append((dx, dy, float(ac[y, x])))
    return peaks


def _basis(peaks: list[tuple[int, int, float]]) -> tuple[np.ndarray, np.ndarray] | None:
    vecs = sorted((np.array(p[:2], float) for p in peaks), key=lambda v: np.hypot(*v))
    if len(vecs) < 2:
        return None
    v1 = vecs[0]
    for v in vecs[1:]:
        cross = abs(v1[0] * v[1] - v1[1] * v[0])
        if cross > 0.2 * np.hypot(*v1) * np.hypot(*v):     # not collinear
            return v1, v
    return None


def classify_lattice(v1: np.ndarray, v2: np.ndarray, tol: float = 0.12) -> tuple[str, float, float]:
    """Layout name, horizontal and vertical repeat (pixels) from a lattice basis."""
    def horizontal(v):
        return abs(v[1]) <= tol * np.hypot(*v)

    def vertical(v):
        return abs(v[0]) <= tol * np.hypot(*v)

    def half(offset, period):
        frac = (offset / period) % 1.0
        return abs(frac - 0.5) <= tol

    for a, b in ((v1, v2), (v2, v1)):
        if horizontal(a) and vertical(b):
            return "grid", abs(a[0]), abs(b[1])
    for a, b in ((v1, v2), (v2, v1)):
        if vertical(a) and half(b[1], a[1]):
            return "half_drop", 2 * abs(b[0]), abs(a[1])
        if horizontal(a) and half(b[0], a[0]):
            return "half_brick", abs(a[0]), 2 * abs(b[1])
    return "diagonal", abs(v1[0]) or abs(v2[0]), abs(v1[1]) or abs(v2[1])


def detect_repeat(tile: np.ndarray, max_side: int = 400) -> dict:
    """Body layout of a panel: repeat type, repeats as a share of panel size, strength, colours."""
    h, w = tile.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else tile
    ac = autocorrelation_2d(small)
    peaks = lattice_peaks(ac)
    basis = _basis(peaks)
    colours = dominant_colours(tile, k=2)
    if basis is None:
        return {"repeat_type": "scattered", "period_x": None, "period_y": None, "strength": 0.0, "colours": colours}
    v1, v2 = basis
    kind, px, py = classify_lattice(v1, v2)
    strength = min(p[2] for p in peaks if (p[0], p[1]) in {tuple(v1.astype(int)), tuple(v2.astype(int))})
    sh, sw = small.shape[:2]
    return {
        "repeat_type": kind,
        "period_x": round(px / sw, 4),       # share of panel width
        "period_y": round(py / sh, 4),       # share of panel height
        "period_x_px": round(px / scale, 1),
        "period_y_px": round(py / scale, 1),
        "strength": round(float(strength), 3),
        "colours": colours,
    }
