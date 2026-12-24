"""Step 3: run border and body analysis over the photos selected in the manifest.

Plain Python, one photo at a time (OpenCV and numpy). Writes three chunked tables and the
repeat-unit tiles, and resumes where it stopped:

    photos        one row per analysed photo (angle, strips found, error)
    border_bands  one row per band of every border strip
    body_repeats  one row per body panel
    tiles/        one PNG per motif band: a single repeat unit
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from saree_design.bands import analyse_photo, body_regions, repeat_unit
from saree_design.body_repeat import detect_repeat
from saree_design.features import load_rgb
from saree_design.parts import done_ids, read_table, write_part


def _colour_columns(colours: list[dict], n: int = 2) -> dict:
    row = {}
    for i in range(n):
        c = colours[i] if i < len(colours) else {}
        row[f"colour{i + 1}_name"] = c.get("name")
        row[f"colour{i + 1}_hex"] = c.get("hex")
        row[f"colour{i + 1}_share"] = c.get("share")
    return row


def analyse_one(image_id: str, path: Path, tiles_dir: Path, assume_strip: bool = False,
                max_side: int = 2000) -> tuple[dict, list[dict], list[dict]]:
    photo = {"image_id": image_id, "angle": None, "strips": 0, "body_panels": 0, "error": None}
    bands_rows, body_rows = [], []
    try:
        image = load_rgb(path, max_side=max_side)
        result = analyse_photo(image, assume_strip=assume_strip)
        straight = result["image"]
        photo["angle"] = round(result["angle"], 2)
        photo["strips"] = len(result["strips"])
        for strip in result["strips"]:
            strip_img = straight[strip["top"]:strip["bottom"]]
            for band in strip["bands"]:
                tile_path = None
                if band.kind == "motif" and band.period_px:
                    tile = repeat_unit(strip_img[band.top:band.bottom], band.period_px)
                    tile_path = tiles_dir / f"{image_id}_s{strip['index']}_b{band.index}.png"
                    Image.fromarray(tile).save(tile_path)
                    tile_path = tile_path.name
                bands_rows.append({
                    "image_id": image_id, "strip_index": strip["index"], "band_index": band.index,
                    "kind": band.kind, "width_ratio": band.width_ratio, "period_ratio": band.period_ratio,
                    "periodicity": band.periodicity, "texture": band.texture,
                    "strip_height_px": strip["bottom"] - strip["top"], "tile": tile_path,
                    **_colour_columns(band.colours),
                })
        if not assume_strip:
            panels = body_regions(straight, [(s["top"], s["bottom"]) for s in result["strips"]])
            for i, (top, bottom) in enumerate(panels):
                rep = detect_repeat(straight[top:bottom])
                body_rows.append({
                    "image_id": image_id, "panel_index": i, "repeat_type": rep["repeat_type"],
                    "period_x": rep["period_x"], "period_y": rep["period_y"], "strength": rep["strength"],
                    **_colour_columns(rep["colours"]),
                })
            photo["body_panels"] = len(panels)
    except Exception as exc:
        photo["error"] = f"{type(exc).__name__}: {exc}"
    return photo, bands_rows, body_rows


BAND_COLUMNS = ["image_id", "strip_index", "band_index", "kind", "width_ratio", "period_ratio", "periodicity",
                "texture", "strip_height_px", "tile", "colour1_name", "colour1_hex", "colour1_share",
                "colour2_name", "colour2_hex", "colour2_share"]
BODY_COLUMNS = ["image_id", "panel_index", "repeat_type", "period_x", "period_y", "strength",
                "colour1_name", "colour1_hex", "colour1_share", "colour2_name", "colour2_hex", "colour2_share"]


_INT_COLUMNS = {"strip_index", "band_index", "strip_height_px", "panel_index", "strips", "body_panels"}
_STR_COLUMNS = {"image_id", "kind", "tile", "repeat_type", "error",
                "colour1_name", "colour1_hex", "colour2_name", "colour2_hex"}


def _typed(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Fixed column types, so every part file has the same Parquet schema even when a
    chunk has only nulls in a column."""
    df = pd.DataFrame(rows, columns=columns)
    for col in columns:
        if col in _INT_COLUMNS:
            df[col] = df[col].astype("Int64")
        elif col in _STR_COLUMNS:
            df[col] = df[col].astype("string")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def run_extraction(manifest_path: str | Path, input_dir: str | Path, work_dir: str | Path,
                   chunk_size: int = 100, progress: bool = True) -> int:
    """Analyse every manifest row with use_for_borders, in chunks. Close-up photos are
    treated as already cropped border strips. Returns the number of photos analysed now."""
    work = Path(work_dir)
    tiles = work / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    manifest = read_table(manifest_path, ["image_id", "path", "view", "use_for_borders"])
    selected = manifest[manifest["use_for_borders"]].sort_values("path")
    done = done_ids(work / "bronze" / "photos")
    todo = selected[~selected["image_id"].isin(done)]

    for start in range(0, len(todo), chunk_size):
        chunk = todo.iloc[start:start + chunk_size]
        photos, bands, bodies = [], [], []
        for row in chunk.itertuples():
            p, b, d = analyse_one(row.image_id, Path(input_dir) / row.path, tiles,
                                  assume_strip=(row.view == "close_up"))
            photos.append(p)
            bands.extend(b)
            bodies.extend(d)
        # Bands and bodies are written before photos, so a crash never marks a photo done without its rows.
        write_part(_typed(bands, BAND_COLUMNS), work / "bronze" / "border_bands")
        write_part(_typed(bodies, BODY_COLUMNS), work / "bronze" / "body_repeats")
        write_part(_typed(photos, ["image_id", "angle", "strips", "body_panels", "error"]), work / "bronze" / "photos")
        if progress:
            print(f"borders: {start + len(chunk)}/{len(todo)} photos")
    return len(todo)
