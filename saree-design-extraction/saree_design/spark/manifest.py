"""Step 2: the manifest. One row per image with its duplicate group, quality flag and view,
plus manual review overrides. Originals are never moved; everything downstream reads this."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from saree_design.spark.dedupe import dedupe

VIEWS = ["folded", "close_up", "flat", "draped", "not_saree", "unknown"]
BORDER_VIEWS = ["folded", "close_up", "flat", "unknown"]


def quality_flag(min_side: int = 400, blur_threshold: float = 60.0):
    return (
        F.when(F.col("error").isNotNull(), "error")
        .when(F.least("width", "height") < min_side, "too_small")
        .when(F.col("blur_score") < blur_threshold, "blurry")
        .when((F.col("brightness") < 25) | (F.col("brightness") > 235), "bad_exposure")
        .otherwise("ok")
    )


def read_reviews(spark: SparkSession, path: str) -> DataFrame:
    """Manual corrections: a CSV with columns path,view (one row per corrected photo)."""
    return (spark.read.csv(path, header=True).select("path", F.lower(F.trim("view")).alias("review_view"))
            .filter(F.col("review_view").isin(VIEWS)).dropDuplicates(["path"]))


def build_manifest(images: DataFrame, tags: DataFrame | None = None, reviews: DataFrame | None = None,
                   max_distance: int = 6, min_side: int = 400, blur_threshold: float = 60.0) -> DataFrame:
    """images: the features table. tags: optional CLIP tags (image_id, clip_view, ...).
    reviews: optional manual overrides (path, review_view)."""
    df = dedupe(images, max_distance).withColumn("quality_flag", quality_flag(min_side, blur_threshold))

    if tags is not None:
        df = df.join(tags, "image_id", "left")
    else:
        df = df.withColumn("clip_view", F.lit(None).cast("string"))
    if reviews is not None:
        df = df.join(reviews, "path", "left")
    else:
        df = df.withColumn("review_view", F.lit(None).cast("string"))

    return (
        df.withColumn("view", F.coalesce("review_view", "clip_view", F.lit("unknown")))
        .withColumn("reviewed", F.col("review_view").isNotNull())
        .withColumn("use_for_borders",
                    F.col("is_canonical") & (F.col("quality_flag") == "ok") & F.col("view").isin(BORDER_VIEWS))
        .drop("review_view")
    )


def summary(manifest: DataFrame) -> DataFrame:
    """Counts per view and quality flag, canonical images only, plus duplicates removed."""
    return (manifest.groupBy("view", "quality_flag")
            .agg(F.sum(F.col("is_canonical").cast("int")).alias("images"),
                 F.sum((~F.col("is_canonical")).cast("int")).alias("duplicates"))
            .orderBy("view", "quality_flag"))
