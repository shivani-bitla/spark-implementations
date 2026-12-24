from pyspark.sql import functions as F

from saree_design.spark.catalog import build_catalog, met_to_catalog, normalise_saree_type


def test_normalise_saree_type(spark):
    titles = ["Pure Kanchipuram silk saree", "BENARASI georgette", "Kanjivaram", "Pochampally ikat", "Ikkat cotton",
              "Plain chiffon", None]
    df = spark.createDataFrame([(t,) for t in titles], "title string")
    got = [r.t for r in df.select(normalise_saree_type(F.col("title")).alias("t")).collect()]
    assert got == ["Kanjeevaram", "Banarasi", "Kanjeevaram", "Pochampally Ikat", "Ikat", None, None]


def test_catalog_union_regions_and_licence(spark):
    met = spark.createDataFrame(
        [(1, "Sari", "Sari", "Silk, metal wrapped thread; Banaras brocade", "19th century", "https://img/1.jpg", ["Textiles"])],
        "objectID long, title string, objectName string, medium string, objectDate string, primaryImage string, tags array<string>")
    personal = spark.createDataFrame(
        [("p1", "personal", "private", "IMG_1.jpg", "Kanjeevaram", None, "IMG_1.jpg", "folded")],
        "image_id string, source string, licence string, title string, saree_type string, period string, "
        "image_ref string, view string")
    shop = spark.createDataFrame(
        [("s1", "shop", "unknown", "x", None, None, "x.jpg", "unknown")], personal.schema)
    cat = {r.image_id: r for r in build_catalog(spark, [personal, met_to_catalog(met), shop]).collect()}
    assert cat["met_1"].saree_type == "Banarasi" and cat["met_1"].region == "Uttar Pradesh"
    assert cat["met_1"].licence == "CC0" and cat["met_1"].can_train_generator
    assert cat["p1"].region == "Tamil Nadu" and cat["p1"].can_train_generator
    assert not cat["s1"].can_train_generator
