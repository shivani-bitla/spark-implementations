"""Contact sheets for the manual review: thumbnail grids per view, plus an HTML index.

Corrections go into a reviews.csv (columns path,view) that the next `sort` run applies.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps


def _thumb(path: Path, size: int) -> Image.Image:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((size, size))
            return img.copy()
    except Exception:
        return Image.new("RGB", (size, size), (200, 0, 0))


def make_contact_sheets(manifest: pd.DataFrame, input_dir: str | Path, out_dir: str | Path,
                        thumb: int = 180, columns: int = 8, per_sheet: int = 64) -> list[Path]:
    """One or more JPEG sheets per view (canonical images only), each tile labelled with its
    number; index.html maps numbers to paths so corrections can be written to reviews.csv."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    canonical = manifest[manifest["is_canonical"]].sort_values(["view", "path"])
    sheets, links = [], []
    label_h = 16
    for view, group in canonical.groupby("view"):
        rows_all = group.reset_index(drop=True)
        for sheet_no, start in enumerate(range(0, len(rows_all), per_sheet)):
            chunk = rows_all.iloc[start:start + per_sheet]
            n_rows = (len(chunk) + columns - 1) // columns
            sheet = Image.new("RGB", (columns * thumb, n_rows * (thumb + label_h)), (255, 255, 255))
            draw = ImageDraw.Draw(sheet)
            entries = []
            for i, row in enumerate(chunk.itertuples()):
                x, y = (i % columns) * thumb, (i // columns) * (thumb + label_h)
                img = _thumb(Path(input_dir) / row.path, thumb)
                sheet.paste(img, (x + (thumb - img.width) // 2, y + (thumb - img.height) // 2))
                number = start + i + 1
                flag = "" if row.quality_flag == "ok" else f" [{row.quality_flag}]"
                draw.text((x + 4, y + thumb + 2), f"{number}{flag}", fill=(0, 0, 0))
                entries.append((number, row.path, row.quality_flag))
            name = f"{view}_{sheet_no + 1:03d}.jpg"
            sheet.save(out / name, quality=85)
            sheets.append(out / name)
            links.append((view, name, entries))

    parts = ["<html><head><meta charset='utf-8'><title>Contact sheets</title></head><body>",
             "<h1>Contact sheets</h1><p>To correct a view, add a line <code>path,view</code> to reviews.csv "
             "(views: folded, close_up, flat, draped, not_saree) and run <code>sort</code> again.</p>"]
    for view, name, entries in links:
        parts.append(f"<h2>{html.escape(view)}: {html.escape(name)}</h2><img src='{html.escape(name)}' width='100%'>")
        parts.append("<details><summary>numbers and paths</summary><ol>")
        parts += [f"<li value='{n}'>{html.escape(p)} ({html.escape(q)})</li>" for n, p, q in entries]
        parts.append("</ol></details>")
    parts.append("</body></html>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    return sheets
