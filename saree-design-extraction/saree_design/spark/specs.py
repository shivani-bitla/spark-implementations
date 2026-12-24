"""Step 6: the layered design spec, one JSON document per saree.

    palette  ground (body colour), border colours by area, zari (metallic) colour if any
    contrast contrasting / matching border vs body
    layers   body:   repeat type, repeats, ground and motif colour
             border: family (if clustered) and bands from the inside edge outwards
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from saree_design.spark.mining import main_strips

METALLIC = ["gold", "antique gold", "silver"]


def _border_layers(border_bands: DataFrame) -> DataFrame:
    strips = main_strips(border_bands)
    bands = strips.groupBy("image_id").agg(F.sort_array(F.collect_list(F.struct(
        "band_index", "kind", "width_ratio", "period_ratio",
        F.col("colour1_name").alias("colour"), F.col("colour2_name").alias("accent"), "tile",
    ))).alias("bands"))

    weighted = strips.select("image_id", F.explode(F.array(
        F.struct(F.col("colour1_name").alias("name"), (F.col("width_ratio") * F.col("colour1_share")).alias("w")),
        F.struct(F.col("colour2_name").alias("name"), (F.col("width_ratio") * F.col("colour2_share")).alias("w")),
    )).alias("c")).select("image_id", "c.name", "c.w").filter(F.col("name").isNotNull())
    by_area = (weighted.groupBy("image_id", "name").agg(F.sum("w").alias("area"))
               .groupBy("image_id")
               .agg(F.sort_array(F.collect_list(F.struct(-F.col("area"), F.col("name")))).alias("ranked"))
               .select("image_id", F.transform("ranked", lambda r: r["name"]).alias("border_colours")))
    return bands.join(by_area, "image_id", "left")


def _body_layer(body_repeats: DataFrame) -> DataFrame:
    best = Window.partitionBy("image_id").orderBy(F.desc("strength"), F.asc("panel_index"))
    return (body_repeats.withColumn("r", F.row_number().over(best)).filter("r = 1")
            .select("image_id", F.struct(
                "repeat_type", "period_x", "period_y",
                F.col("colour1_name").alias("ground"), F.col("colour2_name").alias("motif_colour"),
            ).alias("body")))


def build_specs(border_bands: DataFrame, body_repeats: DataFrame | None = None,
                families: DataFrame | None = None, catalog: DataFrame | None = None) -> DataFrame:
    """(image_id, spec) with spec a JSON string. families: (image_id, strip_index, family);
    catalog: adds source and licence."""
    df = _border_layers(border_bands)
    if body_repeats is not None:
        df = df.join(_body_layer(body_repeats), "image_id", "left")
    else:
        df = df.withColumn("body", F.lit(None).cast(
            "struct<repeat_type:string,period_x:double,period_y:double,ground:string,motif_colour:string>"))
    if families is not None:
        main = main_strips(border_bands).select("image_id", "strip_index").distinct()
        family = main.join(families.select("image_id", "strip_index", "family"), ["image_id", "strip_index"])
        df = df.join(family.select("image_id", "family"), "image_id", "left")
    else:
        df = df.withColumn("family", F.lit(None).cast("int"))
    if catalog is not None:
        df = df.join(catalog.select("image_id", "source", "licence"), "image_id", "left")
    else:
        df = df.withColumn("source", F.lit(None).cast("string")).withColumn("licence", F.lit(None).cast("string"))

    zari = F.get(F.filter("border_colours", lambda c: c.isin(METALLIC)), 0)
    border_ground = F.get("border_colours", 0)
    ground = F.col("body.ground")
    contrast = (F.when(ground.isNull() | border_ground.isNull(), F.lit(None))
                .when(ground == border_ground, "matching").otherwise("contrasting"))

    spec = F.struct(
        F.col("image_id").alias("design"), "source", "licence",
        F.struct(ground.alias("ground"), F.col("border_colours").alias("border"), zari.alias("zari")).alias("palette"),
        contrast.alias("contrast"),
        F.struct(F.col("body"), F.struct("family", "bands").alias("border")).alias("layers"),
    )
    return df.select("image_id", F.to_json(spec).alias("spec"))
