"""Exact and near-duplicate detection on perceptual hashes, in Spark.

Near duplicates (resized, re-compressed, forwarded copies) have perceptual hashes within a
small Hamming distance. Comparing every pair is O(n^2), so candidate pairs come from banding:
split the 64-bit hash into d+1 bands. If two hashes differ in at most d bits, at least one
band is identical (pigeonhole), so joining on (band, value) finds every true pair.
Pairs are then linked into groups with connected components (label propagation).
"""

from __future__ import annotations

import numpy as np
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


COPY_NAME = r"\(\d+\)|copy|whatsapp"


def _bands(max_distance: int) -> list[tuple[int, int]]:
    """(start bit, width) for max_distance + 1 bands covering all 64 bits."""
    chunks = np.array_split(np.arange(64), max_distance + 1)
    return [(int(c[0]), len(c)) for c in chunks]


def candidate_pairs(images: DataFrame, max_distance: int = 6) -> DataFrame:
    """Pairs (id_a, id_b, distance) with Hamming distance <= max_distance, id_a < id_b."""
    hashed = images.filter(F.col("phash").isNotNull()).select("image_id", "phash")
    banded = hashed.select(
        "image_id", "phash",
        F.explode(F.array(*[
            F.struct(F.lit(i).alias("band"),
                     F.shiftright("phash", start).bitwiseAND(F.lit((1 << width) - 1)).alias("value"))
            for i, (start, width) in enumerate(_bands(max_distance))
        ])).alias("b"),
    ).select("image_id", "phash", "b.band", "b.value")

    a, b = banded.alias("a"), banded.alias("b")
    return (
        a.join(b, (F.col("a.band") == F.col("b.band")) & (F.col("a.value") == F.col("b.value"))
               & (F.col("a.image_id") < F.col("b.image_id")))
        .select(F.col("a.image_id").alias("id_a"), F.col("b.image_id").alias("id_b"),
                F.bit_count(F.col("a.phash").bitwiseXOR(F.col("b.phash"))).alias("distance"))
        .filter(F.col("distance") <= max_distance)
        .dropDuplicates(["id_a", "id_b"])
    )


def connected_components(vertices: DataFrame, edges: DataFrame, max_iter: int = 30) -> DataFrame:
    """Label each vertex (column `id`) with the smallest id in its component.
    `edges` has columns src, dst. Iterates min-label propagation until nothing changes."""
    both = edges.select("src", "dst").union(edges.select(F.col("dst").alias("src"), F.col("src").alias("dst"))).distinct()
    both = both.localCheckpoint()
    labels = vertices.select("id", F.col("id").alias("label")).localCheckpoint()
    for _ in range(max_iter):
        neighbour = (both.join(labels, both.src == labels.id)
                     .groupBy(F.col("dst").alias("id")).agg(F.min("label").alias("neighbour_label")))
        updated = (labels.join(neighbour, "id", "left")
                   .select("id", F.least("label", F.coalesce("neighbour_label", "label")).alias("label"))
                   .localCheckpoint())
        changed = updated.join(labels.withColumnRenamed("label", "old"), "id").filter(F.col("label") != F.col("old")).count()
        labels = updated
        if changed == 0:
            break
    return labels


def dedupe(images: DataFrame, max_distance: int = 6) -> DataFrame:
    """Add dup_group, group_size, is_exact_dup and is_canonical to the images table.

    The canonical image of a group is the one with the most pixels, then the biggest file,
    then a name that doesn't look like a copy ("IMG (1).jpg", "copy", "WhatsApp"), then the
    first path, so the original wins over forwarded or resized copies.
    """
    pairs = candidate_pairs(images, max_distance)
    groups = connected_components(
        images.select(F.col("image_id").alias("id")),
        pairs.select(F.col("id_a").alias("src"), F.col("id_b").alias("dst")),
    ).select(F.col("id").alias("image_id"), F.col("label").alias("dup_group"))

    by_group = Window.partitionBy("dup_group")
    by_sha = Window.partitionBy("sha256")
    ranked = Window.partitionBy("dup_group").orderBy(
        F.desc(F.col("width") * F.col("height")), F.desc("file_size"),
        F.asc(F.lower("path").rlike(COPY_NAME).cast("int")), F.asc("path"))
    return (
        images.join(groups, "image_id", "left")
        .withColumn("dup_group", F.coalesce("dup_group", "image_id"))
        .withColumn("group_size", F.count("*").over(by_group))
        .withColumn("is_exact_dup", F.col("sha256").isNotNull() & (F.count("*").over(by_sha) > 1))
        .withColumn("is_canonical", F.row_number().over(ranked) == 1)
    )
