"""Step 4: mining and clustering in Spark MLlib.

- design_items + mine_combinations: each saree becomes a basket of design items
  (border colours, body colours, body layout, band structure) and FP-Growth finds
  combinations that occur together, with association rules (support, confidence, lift).
- border_features + cluster: each border strip becomes a feature vector (band count,
  band kinds, width profile, periodicity) and KMeans groups strips into border families.
- cluster_embeddings: KMeans over patch embeddings (DINOv2) for the motif library.
"""

from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.fpm import FPGrowth
from pyspark.ml.functions import array_to_vector
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

KINDS = ["line", "plain", "motif", "texture"]
MIN_COLOUR_SHARE = 0.2


def main_strips(border_bands: DataFrame) -> DataFrame:
    """Keep the strip with the most bands per photo (ties: the first strip)."""
    counts = border_bands.groupBy("image_id", "strip_index").agg(F.count("*").alias("n_bands"))
    best = Window.partitionBy("image_id").orderBy(F.desc("n_bands"), F.asc("strip_index"))
    chosen = counts.withColumn("r", F.row_number().over(best)).filter("r = 1").select("image_id", "strip_index")
    return border_bands.join(chosen, ["image_id", "strip_index"])


def _colour_items(df: DataFrame, prefix: str) -> DataFrame:
    """(image_id, item) for each colour covering at least MIN_COLOUR_SHARE of a band or panel."""
    return df.select("image_id", F.explode(F.array(
        F.when(F.col("colour1_share") >= MIN_COLOUR_SHARE, F.concat(F.lit(prefix), F.col("colour1_name"))),
        F.when(F.col("colour2_share") >= MIN_COLOUR_SHARE, F.concat(F.lit(prefix), F.col("colour2_name"))),
    )).alias("item")).filter(F.col("item").isNotNull())


def design_items(border_bands: DataFrame, body_repeats: DataFrame | None = None) -> DataFrame:
    """One basket of design items per photo: (image_id, items array<string>)."""
    strips = main_strips(border_bands)
    structure = (strips.groupBy("image_id")
                 .agg(F.sort_array(F.collect_list(F.struct("band_index", "kind"))).alias("bands"))
                 .select("image_id", F.explode(F.array(
                     F.concat(F.lit("border_structure:"), F.array_join(F.transform("bands", lambda b: b["kind"]), "-")),
                     F.concat(F.lit("border_bands:"), F.size("bands").cast("string")),
                 )).alias("item")))
    items = _colour_items(strips, "border:").union(structure)
    if body_repeats is not None:
        items = (items.union(_colour_items(body_repeats, "body:"))
                 .union(body_repeats.select("image_id", F.concat(F.lit("body_layout:"), "repeat_type").alias("item"))))
    return items.groupBy("image_id").agg(F.array_distinct(F.collect_list("item")).alias("items"))


def mine_combinations(baskets: DataFrame, min_support: float = 0.1, min_confidence: float = 0.6):
    """Frequent item sets and association rules. Returns (itemsets, rules) DataFrames."""
    model = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence).fit(baskets)
    total = baskets.count()
    itemsets = (model.freqItemsets.withColumn("size", F.size("items"))
                .withColumn("support", F.round(F.col("freq") / F.lit(total), 3))
                .orderBy(F.desc("freq"), F.desc("size")))
    rules = model.associationRules.orderBy(F.desc("lift"), F.desc("confidence"))
    return itemsets, rules


def border_features(border_bands: DataFrame, max_bands: int = 6) -> DataFrame:
    """One feature row per border strip."""
    agg = border_bands.groupBy("image_id", "strip_index").agg(
        F.count("*").alias("n_bands"),
        *[F.sum((F.col("kind") == k).cast("int")).alias(f"n_{k}") for k in KINDS],
        *[F.sum(F.when(F.col("kind") == k, F.col("width_ratio")).otherwise(0.0)).alias(f"w_{k}") for k in KINDS],
        F.max("periodicity").alias("max_periodicity"),
        F.coalesce(F.avg(F.when(F.col("kind") == "motif", F.col("period_ratio"))), F.lit(0.0)).alias("motif_period"),
        F.sort_array(F.collect_list(F.struct("band_index", "width_ratio", "kind"))).alias("bands"),
    )
    widths = F.transform("bands", lambda b: b["width_ratio"])
    return agg.select(
        "*",
        F.array_join(F.transform("bands", lambda b: b["kind"]), "-").alias("structure"),
        *[F.coalesce(F.get(widths, i), F.lit(0.0)).alias(f"width_{i}") for i in range(max_bands)],
    ).drop("bands")


BORDER_FEATURE_COLUMNS = (["n_bands"] + [f"n_{k}" for k in KINDS] + [f"w_{k}" for k in KINDS]
                          + ["max_periodicity", "motif_period"] + [f"width_{i}" for i in range(6)])


def cluster(features: DataFrame, input_cols: list[str] | None = None, vector_col: str | None = None,
            k: int = 8, seed: int = 42, prediction_col: str = "cluster") -> tuple[DataFrame, float | None]:
    """Standardise and KMeans-cluster rows. Give either numeric input_cols or a vector column.
    Returns (rows with a cluster column, silhouette score or None)."""
    n = features.count()
    k = min(k, n)
    if k < 2:  # KMeans needs k >= 2; with one row (or k=1) everything is cluster 0
        return features.withColumn(prediction_col, F.lit(0)), None
    stages = []
    if vector_col is None:
        stages.append(VectorAssembler(inputCols=input_cols, outputCol="_raw", handleInvalid="keep"))
        vector_col = "_raw"
    stages += [StandardScaler(inputCol=vector_col, outputCol="_scaled", withMean=True, withStd=True),
               KMeans(featuresCol="_scaled", predictionCol=prediction_col, k=k, seed=seed)]
    model = Pipeline(stages=stages).fit(features)
    result = model.transform(features)
    silhouette = None
    if k > 1 and result.select(prediction_col).distinct().count() > 1:
        silhouette = ClusteringEvaluator(featuresCol="_scaled", predictionCol=prediction_col).evaluate(result)
    return result.drop("_raw", "_scaled"), silhouette


def border_families(border_bands: DataFrame, k: int = 8, seed: int = 42) -> tuple[DataFrame, DataFrame, float | None]:
    """Cluster border strips into families. Returns (strips with family, family summary, silhouette)."""
    feats = border_features(border_bands).fillna(0.0, subset=BORDER_FEATURE_COLUMNS)
    clustered, silhouette = cluster(feats, BORDER_FEATURE_COLUMNS, k=k, seed=seed, prediction_col="family")
    common = Window.partitionBy("family").orderBy(F.desc("n"))
    top_structure = (clustered.groupBy("family", "structure").agg(F.count("*").alias("n"))
                     .withColumn("r", F.row_number().over(common)).filter("r = 1")
                     .select("family", F.col("structure").alias("typical_structure")))
    summary = (clustered.groupBy("family").agg(
        F.count("*").alias("strips"),
        F.round(F.avg("n_bands"), 1).alias("avg_bands"),
        F.round(F.avg("w_motif"), 3).alias("avg_motif_width"),
        F.round(F.avg("motif_period"), 3).alias("avg_motif_period"),
    ).join(top_structure, "family").orderBy(F.desc("strips")))
    return clustered, summary, silhouette


def cluster_embeddings(embeddings: DataFrame, k: int = 30, seed: int = 42) -> tuple[DataFrame, float | None]:
    """KMeans over an array<float> `embedding` column (e.g. DINOv2 patch embeddings)."""
    vectors = embeddings.withColumn("_vec", array_to_vector("embedding"))
    result, silhouette = cluster(vectors, vector_col="_vec", k=k, seed=seed, prediction_col="motif_cluster")
    return result.drop("_vec"), silhouette
