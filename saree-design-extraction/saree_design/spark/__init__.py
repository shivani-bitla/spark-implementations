"""Spark steps: everything that works on tables rather than pixels."""

from pyspark.sql import SparkSession


def get_spark(app: str = "saree-design", master: str | None = None, shuffle_partitions: int = 8) -> SparkSession:
    """A SparkSession for local runs (laptop or Colab). Uses local[*] unless a master is given
    or one is already configured (e.g. spark-submit)."""
    builder = SparkSession.builder.appName(app).config("spark.sql.shuffle.partitions", str(shuffle_partitions))
    if master:
        builder = builder.master(master)
    elif not SparkSession.getActiveSession():
        builder = builder.master("local[*]")
    return builder.getOrCreate()
