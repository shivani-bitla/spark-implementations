"""Chunked Parquet output for the Python (non-Spark) steps, so they can resume."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def done_ids(out_dir: str | Path, column: str = "image_id") -> set[str]:
    parts = sorted(Path(out_dir).glob("part-*.parquet"))
    if not parts:
        return set()
    return set(pd.concat([pd.read_parquet(p, columns=[column]) for p in parts])[column])


def write_part(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"part-{len(list(out.glob('part-*.parquet'))):05d}.parquet"
    df.to_parquet(path, index=False)
    return path


def read_table(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet table written by Spark or by write_part (a directory of part files)."""
    return pd.read_parquet(path, columns=columns)
