"""Batch job: read the sales CSV, build three reports, write them as Parquet."""

import argparse

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DateType, DoubleType, IntegerType, StringType, StructField, StructType,
)

from sales_analytics.transforms import (
    monthly_category_revenue, revenue_by_region, top_products,
)

SALES_SCHEMA = StructType([
    StructField("order_id", IntegerType(), False),
    StructField("order_date", DateType(), False),
    StructField("region", StringType(), False),
    StructField("product", StringType(), False),
    StructField("category", StringType(), False),
    StructField("quantity", IntegerType(), False),
    StructField("unit_price", DoubleType(), False),
])


def main() -> None:
    parser = argparse.ArgumentParser(description="Sales analytics batch job")
    parser.add_argument("--input", default="data/sales.csv")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("sales-analytics").getOrCreate()
    sales = spark.read.csv(args.input, header=True, schema=SALES_SCHEMA)

    reports = {
        "revenue_by_region": revenue_by_region(sales),
        "monthly_category_revenue": monthly_category_revenue(sales),
        "top_products": top_products(sales),
    }
    for name, df in reports.items():
        print(f"\n== {name} ==")
        df.show(truncate=False)
        df.write.mode("overwrite").parquet(f"{args.output}/{name}")

    spark.stop()


if __name__ == "__main__":
    main()
