"""Accuracy of the border and body analysis against synthetic ground truth.

The same report can be run against hand-labelled real photos: write a truth JSON in the
same shape ({path: {"body_layout": ..., "border": [{"kind": ..., "period": ...}, ...]}}).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from saree_design.parts import read_table


def evaluate(work_dir: str | Path, truth_path: str | Path) -> dict:
    work = Path(work_dir)
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    manifest = read_table(work / "silver" / "manifest", ["image_id", "path"])
    bands = read_table(work / "bronze" / "border_bands").merge(manifest, on="image_id")
    body = read_table(work / "bronze" / "body_repeats").merge(manifest, on="image_id")

    rows = []
    for path, t in truth.items():
        b = bands[bands["path"] == path]
        b = b[b["strip_index"] == (b.groupby("strip_index").size().idxmax() if len(b) else 0)].sort_values("band_index")
        true_kinds = [x["kind"] for x in t["border"]]
        found_kinds = list(b["kind"])
        true_periods = sorted(x["period"] for x in t["border"] if x["kind"] == "motif")
        found_periods = sorted(round(r.period_ratio * r.strip_height_px) for r in b.itertuples()
                               if r.kind == "motif" and pd.notna(r.period_ratio))
        layouts = list(body[body["path"] == path]["repeat_type"])
        rows.append({
            "path": path,
            "structure_ok": true_kinds == found_kinds,
            "band_count_ok": len(true_kinds) == len(found_kinds),
            "periods_ok": all(any(abs(f - p) <= 1 for f in found_periods) for p in true_periods),
            "body_panels_ok": sum(layout == t["body_layout"] for layout in layouts),
            "body_panels": len(layouts),
            "true": "-".join(true_kinds) + f" / {t['body_layout']}",
            "found": "-".join(found_kinds) + f" / {','.join(layouts)}",
        })
    df = pd.DataFrame(rows)
    return {
        "photos": len(df),
        "border_structure_accuracy": round(df["structure_ok"].mean(), 3),
        "band_count_accuracy": round(df["band_count_ok"].mean(), 3),
        "motif_period_accuracy": round(df["periods_ok"].mean(), 3),
        "body_layout_accuracy": round(df["body_panels_ok"].sum() / max(1, df["body_panels"].sum()), 3),
        "details": df,
    }
