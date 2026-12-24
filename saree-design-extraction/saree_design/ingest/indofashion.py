"""IndoFashion: labelled images of Indian ethnic wear (Rajput & Aneja, ICCV 2021 workshops).

Download the dataset yourself from its Kaggle or GitHub page and accept its terms. Its
metadata files are JSON Lines with one product per line (fields such as image_url,
image_path, brand, product_title, class_label). Only the saree rows are used.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def load_sarees(spark: SparkSession, metadata_path: str) -> DataFrame:
    """Saree rows from one or more IndoFashion metadata files (path or glob)."""
    df = spark.read.json(metadata_path)
    label = next((c for c in ("class_label", "label", "category") if c in df.columns), None)
    if label is None:
        raise ValueError(f"no class label column in {metadata_path}: {df.columns}")
    return df.filter(F.lower(F.col(label)).contains("saree"))
