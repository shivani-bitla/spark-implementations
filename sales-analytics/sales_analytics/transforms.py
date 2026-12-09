"""Pure DataFrame transformations, kept separate from I/O so they are easy to test."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def with_revenue(sales: DataFrame) -> DataFrame:
    """Add a revenue column (quantity * unit_price) and a month column (yyyy-MM)."""
    return sales.withColumn(
        "revenue", F.round(F.col("quantity") * F.col("unit_price"), 2)
    ).withColumn("month", F.date_format("order_date", "yyyy-MM"))


def revenue_by_region(sales: DataFrame) -> DataFrame:
    """Total revenue and order count per region, highest revenue first."""
    return (
        with_revenue(sales)
        .groupBy("region")
        .agg(
            F.round(F.sum("revenue"), 2).alias("total_revenue"),
            F.count("order_id").alias("orders"),
        )
        .orderBy(F.desc("total_revenue"))
    )


def monthly_category_revenue(sales: DataFrame) -> DataFrame:
    """Revenue per month and category, with each category's share of that month."""
    monthly = (
        with_revenue(sales)
        .groupBy("month", "category")
        .agg(F.round(F.sum("revenue"), 2).alias("revenue"))
    )
    month_window = Window.partitionBy("month")
    return monthly.withColumn(
        "share_of_month",
        F.round(F.col("revenue") / F.sum("revenue").over(month_window), 3),
    ).orderBy("month", F.desc("revenue"))


def top_products(sales: DataFrame, n: int = 3) -> DataFrame:
    """The n best-selling products by units sold, ranked with dense_rank."""
    units = sales.groupBy("product").agg(F.sum("quantity").alias("units_sold"))
    rank_window = Window.orderBy(F.desc("units_sold"))
    return (
        units.withColumn("rank", F.dense_rank().over(rank_window))
        .filter(F.col("rank") <= n)
        .orderBy("rank", "product")
    )
