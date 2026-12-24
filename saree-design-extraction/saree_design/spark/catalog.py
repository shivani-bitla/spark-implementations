"""Step 5: one catalog across sources (personal photos, IndoFashion, the Met, ...).

Each source has its own schema and its own spelling of saree types ("Kanchipuram silk",
"kanjivaram", "Kanjeevaram"). Every source is mapped to the same columns, saree types are
normalised with alias patterns, and a small reference table of weaving regions is
broadcast-joined to add the region a style comes from.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

CATALOG_COLUMNS = ["image_id", "source", "licence", "title", "saree_type", "region", "period",
                   "image_ref", "view", "can_train_generator"]

# Canonical saree type -> lowercase regex of spellings seen in titles and metadata.
# Order matters: the first match wins, so more specific patterns come first.
SAREE_TYPE_PATTERNS: list[tuple[str, str]] = [
    ("Kanjeevaram", r"kanj[ie]e?varam|kanchipuram|kancheepuram|kanchi\b"),
    ("Banarasi", r"ban[ae]ras|benaras|varanasi"),
    ("Paithani", r"paithani"),
    ("Patola", r"patola"),
    ("Pochampally Ikat", r"pochampall?[iy]"),
    ("Sambalpuri", r"sambalpuri"),
    ("Ikat", r"\bikk?at\b"),
    ("Bandhani", r"bandhani|bandhej|bandini"),
    ("Chanderi", r"chanderi"),
    ("Maheshwari", r"maheshwari"),
    ("Jamdani", r"jamdani"),
    ("Baluchari", r"baluchari"),
    ("Tant", r"\btant\b"),
    ("Kota Doria", r"kota\s*doria|\bkota\b"),
    ("Chikankari", r"chikan"),
    ("Mysore Silk", r"mysore"),
    ("Gadwal", r"gadwal"),
    ("Uppada", r"uppada"),
    ("Mangalagiri", r"mangalagiri"),
    ("Kasavu", r"kasavu|kerala"),
]

# Saree type -> main weaving state. Many of these are registered Geographical Indications
# (India's GI registry); check the registry before quoting a GI status.
GI_REGIONS: list[tuple[str, str]] = [
    ("Kanjeevaram", "Tamil Nadu"), ("Banarasi", "Uttar Pradesh"), ("Paithani", "Maharashtra"),
    ("Patola", "Gujarat"), ("Pochampally Ikat", "Telangana"), ("Sambalpuri", "Odisha"),
    ("Chanderi", "Madhya Pradesh"), ("Maheshwari", "Madhya Pradesh"), ("Jamdani", "West Bengal"),
    ("Baluchari", "West Bengal"), ("Tant", "West Bengal"), ("Kota Doria", "Rajasthan"),
    ("Chikankari", "Uttar Pradesh"), ("Mysore Silk", "Karnataka"), ("Gadwal", "Telangana"),
    ("Uppada", "Andhra Pradesh"), ("Mangalagiri", "Andhra Pradesh"), ("Kasavu", "Kerala"),
    ("Bandhani", "Gujarat"),
]

# Licences that allow training a generator whose output may be sold.
GENERATOR_SAFE_LICENCES = ["private", "CC0"]


def normalise_saree_type(text: Column) -> Column:
    lowered = F.lower(F.coalesce(text, F.lit("")))
    expr = F.lit(None).cast("string")
    for name, pattern in reversed(SAREE_TYPE_PATTERNS):
        expr = F.when(lowered.rlike(pattern), F.lit(name)).otherwise(expr)
    return expr


def gi_regions(spark: SparkSession) -> DataFrame:
    return spark.createDataFrame(GI_REGIONS, "saree_type string, region string")


def personal_to_catalog(manifest: DataFrame, tags: DataFrame | None = None) -> DataFrame:
    """Canonical personal photos. A CLIP saree_type tag (if present) gives the type."""
    df = manifest.filter("is_canonical")
    type_text = F.col("saree_type") if "saree_type" in df.columns else F.lit(None).cast("string")
    return df.select(
        "image_id", F.col("source"), F.col("licence"), F.col("path").alias("title"),
        normalise_saree_type(type_text).alias("saree_type"), F.lit(None).cast("string").alias("period"),
        F.col("path").alias("image_ref"), "view",
    )


def met_to_catalog(met: DataFrame) -> DataFrame:
    text = F.concat_ws(" ", "title", "objectName", "medium", F.array_join(F.coalesce("tags", F.array()), " "))
    return met.select(
        F.concat(F.lit("met_"), F.col("objectID").cast("string")).alias("image_id"),
        F.lit("met").alias("source"), F.lit("CC0").alias("licence"), F.col("title"),
        normalise_saree_type(text).alias("saree_type"), F.col("objectDate").alias("period"),
        F.col("primaryImage").alias("image_ref"), F.lit("unknown").alias("view"),
    )


def indofashion_to_catalog(rows: DataFrame) -> DataFrame:
    ref = "image_path" if "image_path" in rows.columns else "image_url"
    title = F.col("product_title") if "product_title" in rows.columns else F.lit(None).cast("string")
    return rows.select(
        F.concat(F.lit("indofashion_"), F.substring(F.sha2(F.col(ref), 256), 1, 16)).alias("image_id"),
        F.lit("indofashion").alias("source"), F.lit("indofashion-terms").alias("licence"), title.alias("title"),
        normalise_saree_type(title).alias("saree_type"), F.lit(None).cast("string").alias("period"),
        F.col(ref).alias("image_ref"), F.lit("unknown").alias("view"),
    )


def build_catalog(spark: SparkSession, parts: list[DataFrame]) -> DataFrame:
    """Union the per-source tables, add GI regions (broadcast join) and the generator-licence flag."""
    combined = parts[0]
    for part in parts[1:]:
        combined = combined.unionByName(part)
    return (combined.join(F.broadcast(gi_regions(spark)), "saree_type", "left")
            .withColumn("can_train_generator", F.col("licence").isin(GENERATOR_SAFE_LICENCES))
            .dropDuplicates(["image_id"])
            .select(*CATALOG_COLUMNS))


def catalog_summary(catalog: DataFrame) -> DataFrame:
    return (catalog.groupBy("source", "saree_type", "region")
            .agg(F.count("*").alias("images"))
            .orderBy("source", F.desc("images")))
