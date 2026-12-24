"""Border analysis: straighten a photo, find border strips, split a strip into bands,
and measure each band's repeat along its length.

The ideas, in order:

1. In a folded saree photo the border shows up as long straight strips. The dominant
   line angle (Hough transform) is used to rotate the photo so the strips are horizontal.
2. Reading the image row by row, the colour and texture stay roughly constant inside a
   band and jump at band edges. Optimal piecewise-constant segmentation of the row
   profile finds those edges.
3. A border band repeats along its length, so the autocorrelation of the band along x
   has a peak at the repeat period. The strength of that peak says whether the band is
   a repeating motif.
4. A border strip is a run of narrow bands (narrow compared with the photo) that contains
   at least one motif band. Tall bands are body or background.

Thresholds are tuned on synthetic strips (see saree_design.synthetic) and need checking
on a sample of real photos.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from saree_design.palette import dominant_colours, rgb_to_lab


@dataclass
class Band:
    index: int
    top: int                    # rows in the strip, top inclusive, bottom exclusive
    bottom: int
    width_ratio: float          # band height / strip height
    kind: str                   # line | plain | motif | texture
    period_px: float | None     # repeat length along the strip, pixels
    period_ratio: float | None  # repeat length / strip height (scale-free)
    periodicity: float          # autocorrelation peak, 0..1
    texture: float              # mean std of lightness across the band
    colours: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- straightening

def dominant_angle(image: np.ndarray) -> tuple[float, bool]:
    """Angle (degrees) of the dominant straight lines, folded into [-45, 45),
    and whether those lines are closer to vertical than horizontal."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = 800 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(gray, 50, 150)
    min_len = int(0.3 * max(gray.shape))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0, False
    x1, y1, x2, y2 = lines.reshape(-1, 4).T.astype(float)
    angles = np.degrees(np.arctan2(y2 - y1, x2 - x1))         # (-180, 180]
    lengths = np.hypot(x2 - x1, y2 - y1)
    folded = (angles + 45) % 90 - 45                          # deviation from the nearest axis
    order = np.argsort(folded)
    cumulative = np.cumsum(lengths[order])
    median = float(folded[order][np.searchsorted(cumulative, cumulative[-1] / 2)])
    is_vertical = (np.round((angles - folded) / 90) % 2).astype(bool)
    vertical = lengths[is_vertical].sum() > lengths[~is_vertical].sum()
    return median, bool(vertical)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate about the centre (positive = counter-clockwise on screen), keeping the full image."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def straighten(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate so the dominant straight lines (border edges, folds) are horizontal.
    Returns the rotated image and the rotation applied, in degrees."""
    angle, vertical = dominant_angle(image)
    total = angle + (90.0 if vertical else 0.0)
    if abs(total) < 0.3:
        return image, 0.0
    return rotate(image, total), total


# ---------------------------------------------------------------- segmentation

def row_features(image: np.ndarray) -> np.ndarray:
    """Per-row features: mean L, a, b and the spread of L across the row."""
    lab = rgb_to_lab(image)
    return np.column_stack([lab.mean(axis=1), lab[:, :, 0].std(axis=1)])


def segment_rows(features: np.ndarray, penalty: float, min_len: int) -> list[int]:
    """Optimal piecewise-constant segmentation (least squares plus a penalty per segment).

    Returns boundaries [0, b1, ..., n]. O(n^2), fine for the few hundred rows used here.
    """
    n = len(features)
    s1 = np.vstack([np.zeros(features.shape[1]), np.cumsum(features, axis=0)])
    s2 = np.concatenate([[0.0], np.cumsum((features ** 2).sum(axis=1))])
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    prev = np.zeros(n + 1, dtype=int)
    for j in range(min_len, n + 1):
        starts = np.arange(0, j - min_len + 1)
        lengths = j - starts
        cost = (s2[j] - s2[starts]) - ((s1[j] - s1[starts]) ** 2).sum(axis=1) / lengths
        total = best[starts] + cost + penalty
        i = int(np.argmin(total))
        best[j], prev[j] = total[i], starts[i]
    bounds, j = [n], n
    while j > 0:
        j = prev[j]
        bounds.append(j)
    return bounds[::-1]


def _boundaries(image: np.ndarray, rows: int, penalty: float, min_frac: float) -> list[int]:
    """Band boundaries in the image's own row coordinates, found on a copy resized to `rows`."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (min(w, 800), rows), interpolation=cv2.INTER_AREA)
    feats = row_features(small)
    bounds = segment_rows(feats, penalty=penalty, min_len=max(2, int(round(rows * min_frac))))
    return sorted({int(round(b * h / rows)) for b in bounds})


# ---------------------------------------------------------------- periodicity

def repeat_period(band: np.ndarray, min_period: int = 4, max_fraction: float = 0.5,
                  max_rows: int = 32) -> tuple[float | None, float]:
    """Repeat length along x (pixels) and its strength (0..1) from row autocorrelations.

    All three CIELAB channels are used, so gold on mustard (similar lightness, different hue)
    still shows its repeat."""
    lab = rgb_to_lab(band)
    if lab.shape[0] > max_rows:
        lab = lab[np.linspace(0, lab.shape[0] - 1, max_rows).astype(int)]
    rows = np.concatenate([lab[:, :, c] for c in range(3)], axis=0)  # each channel as extra rows
    signal = rows - rows.mean(axis=1, keepdims=True)
    width = signal.shape[1]
    spectrum = np.fft.rfft(signal, n=2 * width, axis=1)
    ac = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :width].sum(axis=0)
    if ac[0] <= 1e-6:
        return None, 0.0
    ac = (ac / (width - np.arange(width))) / (ac[0] / width)  # unbiased, normalised to 1 at lag 0

    lo, hi = min_period, int(width * max_fraction)
    if hi <= lo + 2:
        return None, 0.0
    window = ac[lo:hi]
    peaks = [i for i in range(1, len(window) - 1) if window[i] >= window[i - 1] and window[i] >= window[i + 1]]
    if not peaks:
        return None, 0.0
    best = max(peaks, key=lambda i: window[i])
    # Prefer the fundamental: an earlier peak nearly as strong whose multiple is the best peak.
    for i in peaks:
        if i < best and window[i] >= 0.85 * window[best]:
            ratio = (best + lo) / (i + lo)
            if abs(ratio - round(ratio)) < 0.1:
                best = i
                break
    strength = float(np.clip(window[best], 0.0, 1.0))
    # Refine to sub-pixel with a parabola through the peak.
    y0, y1, y2 = window[best - 1], window[best], window[best + 1]
    denom = y0 - 2 * y1 + y2
    offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
    return float(best + lo + offset), strength


def repeat_unit(band: np.ndarray, period_px: float) -> np.ndarray:
    """One repeat of the band, cut from the middle of the band."""
    width = band.shape[1]
    p = max(1, int(round(period_px)))
    start = max(0, (width - p) // 2)
    return band[:, start:start + p].copy()


# ---------------------------------------------------------------- bands and strips

MOTIF_PERIODICITY = 0.35
PLAIN_TEXTURE = 5.0
LINE_MAX_RATIO = 0.15


def classify_band(crop: np.ndarray, width_ratio: float) -> tuple[str, float | None, float, float]:
    lightness = rgb_to_lab(crop)[:, :, 0]
    texture = float(lightness.std(axis=1).mean())
    period, strength = repeat_period(crop)
    if period is not None and strength >= MOTIF_PERIODICITY and texture >= PLAIN_TEXTURE:
        kind = "motif"
    elif texture < PLAIN_TEXTURE:
        kind = "line" if width_ratio <= LINE_MAX_RATIO else "plain"
        period = None
    else:
        kind = "texture"
    return kind, period, strength, texture


def _merge_periodic(strip: np.ndarray, bounds: list[int]) -> list[int]:
    """Merge neighbouring segments that repeat with the same period.

    Row means change across a motif's shape (the tip of a temple tooth versus its base), so
    segmentation can cut one motif band into slices. Slices of one band share its period.
    """
    def raw(top, bottom):
        crop = strip[top:bottom]
        texture = float(rgb_to_lab(crop)[:, :, 0].std(axis=1).mean())
        if texture < PLAIN_TEXTURE:     # plain slices have no motif to share, however periodic
            return None, 0.0
        return repeat_period(crop)

    merged = list(bounds)
    i = 1
    while i < len(merged) - 1:
        (p1, s1), (p2, s2) = raw(merged[i - 1], merged[i]), raw(merged[i], merged[i + 1])
        periodic = p1 is not None and p2 is not None and s1 >= MOTIF_PERIODICITY and s2 >= MOTIF_PERIODICITY
        same = periodic and abs(p1 - p2) / max(p1, p2) < 0.1
        # A slice straddling two motif bands repeats at a common multiple of their periods
        # (e.g. 240 next to 48). Fold it into the neighbour whose period divides it, if it is thinner.
        multiple = False
        if periodic:
            ratio = max(p1, p2) / min(p1, p2)
            h1, h2 = merged[i] - merged[i - 1], merged[i + 1] - merged[i]
            thin_is_long_period = (p1 > p2 and h1 < h2) or (p2 > p1 and h2 < h1)
            multiple = ratio >= 2.8 and abs(ratio - round(ratio)) < 0.15 and thin_is_long_period
        if same or multiple:
            del merged[i]
        else:
            i += 1
    return merged


def _make_bands(strip: np.ndarray, bounds: list[int], colours: int) -> list[Band]:
    h = strip.shape[0]
    bands: list[Band] = []
    for top, bottom in zip(bounds[:-1], bounds[1:]):
        if bottom - top < 1:
            continue
        crop = strip[top:bottom]
        ratio = (bottom - top) / h
        kind, period, strength, texture = classify_band(crop, ratio)
        bands.append(Band(
            index=len(bands), top=top, bottom=bottom, width_ratio=round(ratio, 4), kind=kind,
            period_px=None if period is None else round(period, 2),
            period_ratio=None if period is None else round(period / h, 4),
            periodicity=round(strength, 3), texture=round(texture, 2),
            colours=dominant_colours(crop, k=colours),
        ))
    return bands


def _same_plain(a: Band, b: Band) -> bool:
    """Two neighbouring plain or line bands of the same colour are one band."""
    return (a.kind in ("line", "plain") and b.kind in ("line", "plain")
            and bool(a.colours) and bool(b.colours) and a.colours[0]["name"] == b.colours[0]["name"])


def motif_ground(strip: np.ndarray, band: Band) -> str | None:
    """The ground colour of a motif band: the dominant colour of its top and bottom rows,
    where motif shapes are thinnest. (The band's overall dominant colour can be the motif
    itself when motifs are dense.)"""
    edge = max(1, int(0.15 * (band.bottom - band.top)))
    rows = np.vstack([strip[band.top:band.top + edge], strip[band.bottom - edge:band.bottom]])
    colours = dominant_colours(rows, k=2)
    return colours[0]["name"] if colours else None


def _merge_index(bands: list[Band], strip: np.ndarray) -> int | None:
    """Index i such that bands i and i+1 should be one band, or None.

    - neighbouring plain/line bands of the same colour
    - a sliver (under 1.5% of the strip, at least 2 px) joins its neighbour
    - a plain margin in the ground colour of the neighbouring motif band is part of that band
    """
    strip_height = strip.shape[0]
    sliver = max(2, int(0.015 * strip_height))
    for i, (a, b) in enumerate(zip(bands, bands[1:])):
        if _same_plain(a, b):
            return i
    for i, band in enumerate(bands):
        if band.bottom - band.top <= sliver and len(bands) > 1:
            return i - 1 if i == len(bands) - 1 else i
    for i, (a, b) in enumerate(zip(bands, bands[1:])):
        if a.kind in ("line", "plain") and b.kind == "motif" and a.colours and a.colours[0]["name"] == motif_ground(strip, b):
            return i
        if b.kind in ("line", "plain") and a.kind == "motif" and b.colours and b.colours[0]["name"] == motif_ground(strip, a):
            return i
    return None


def split_bands(strip: np.ndarray, rows: int = 200, penalty: float = 3000.0,
                min_frac: float = 0.02, colours: int = 2) -> list[Band]:
    """Split a straightened border strip (bands running left to right) into bands."""
    bounds = _merge_periodic(strip, _boundaries(strip, rows, penalty, min_frac))
    bands = _make_bands(strip, bounds, colours)
    for _ in range(len(bands)):
        i = _merge_index(bands, strip)
        if i is None:
            break
        cuts = [b.top for b in bands] + [bands[-1].bottom]
        del cuts[i + 1]
        bands = _make_bands(strip, cuts, colours)
    return bands


EDGE_MOTIF_MAX = 0.05


def _trim_edges(strip: np.ndarray, top: int, bottom: int) -> tuple[int, int, list[Band]]:
    """Drop slivers of the neighbouring body that a strip boundary picked up: a motif band
    thinner than EDGE_MOTIF_MAX at either edge (real motif bands are wider than that)."""
    bands = split_bands(strip[top:bottom])
    while len(bands) > 1 and bands[-1].kind == "motif" and bands[-1].width_ratio < EDGE_MOTIF_MAX:
        bottom = top + bands[-1].top
        bands = split_bands(strip[top:bottom])
    while len(bands) > 1 and bands[0].kind == "motif" and bands[0].width_ratio < EDGE_MOTIF_MAX:
        top = top + bands[0].bottom
        bands = split_bands(strip[top:bottom])
    return top, bottom, bands


def find_border_strips(image: np.ndarray, rows: int = 400, penalty: float = 3000.0,
                       tall_fraction: float = 0.25) -> list[tuple[int, int]]:
    """Row ranges of border strips in a straightened photo.

    A strip is a maximal run of segments that are each shorter than `tall_fraction`
    of the photo and that contains at least one repeating motif segment.
    """
    h = image.shape[0]
    bounds = _boundaries(image, rows, penalty, min_frac=0.01)
    segments = []
    for top, bottom in zip(bounds[:-1], bounds[1:]):
        tall = (bottom - top) / h > tall_fraction
        kind = "tall" if tall else classify_band(image[top:bottom], (bottom - top) / h)[0]
        segments.append((top, bottom, kind))

    strips, run = [], []
    for seg in segments + [(h, h, "tall")]:
        if seg[2] != "tall":
            run.append(seg)
            continue
        if any(s[2] == "motif" for s in run):
            strips.append((run[0][0], run[-1][1]))
        run = []
    return strips


def analyse_photo(image: np.ndarray, assume_strip: bool = False) -> dict:
    """Straighten a photo and analyse every border strip in it.

    With assume_strip=True the photo is treated as an already cropped border strip
    (useful for close-ups and as a manual fallback).
    Returns {"angle", "strips": [{"index", "top", "bottom", "bands": [Band, ...]}], "image"}.
    """
    straight, angle = straighten(image)
    ranges = [(0, straight.shape[0])] if assume_strip else find_border_strips(straight)
    strips = []
    for i, (top, bottom) in enumerate(ranges):
        if assume_strip:
            bands = split_bands(straight[top:bottom])
        else:
            top, bottom, bands = _trim_edges(straight, top, bottom)
        strips.append({"index": i, "top": top, "bottom": bottom, "bands": bands})
    return {"angle": angle, "strips": strips, "image": straight}


def body_regions(image: np.ndarray, strips: list[tuple[int, int]], min_fraction: float = 0.2) -> list[tuple[int, int]]:
    """Row ranges between and around border strips that are tall enough to be body panels."""
    h = image.shape[0]
    edges = [0] + [v for s in sorted(strips) for v in s] + [h]
    gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    return [(a, b) for a, b in gaps if (b - a) / h >= min_fraction]
