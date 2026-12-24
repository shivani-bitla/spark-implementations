# Spark Implementations

Apache Spark projects in PySpark, one per folder. Each one keeps its transformations separate from I/O so they can be unit-tested against a local SparkSession.

## Projects

| Folder | What it shows | Status |
|---|---|---|
| [sales-analytics](sales-analytics) | Batch job on a sales CSV: explicit schema, aggregations, window functions (share of month, dense_rank), Parquet output, pytest | Done |
| [saree-design-extraction](saree-design-extraction) | Saree photo collection + public image sets and museum archives turned into border, motif, placement and colour data; Spark for dedupe, multi-source joins, FP-Growth and KMeans | Built; tested on synthetic data |
| streaming-clickstream | Structured Streaming with event-time windows and watermarks | Planned |
| spark-sql-etl | Multi-table joins and Spark SQL views over a star schema | Planned |
| delta-lake-upserts | MERGE-based upserts and time travel with Delta Lake | Planned |

## Stack

Python 3.10+, PySpark 4.3, pytest. Spark needs Java 17 or 21 on your PATH.

## Run sales-analytics

```bash
cd sales-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m sales_analytics.job            # reads data/sales.csv, writes output/*.parquet
pytest                                   # 3 tests, local[1] SparkSession
```

Sample output:

```
== revenue_by_region ==
+------+-------------+------+
|region|total_revenue|orders|
+------+-------------+------+
|East  |2480.0       |3     |
|North |1152.0       |3     |
|West  |1065.0       |3     |
|South |491.0        |3     |
+------+-------------+------+
```

## Reports

- `revenue_by_region`: total revenue and orders per region.
- `monthly_category_revenue`: revenue per month and category, plus each category's share of the month (window function).
- `top_products`: best sellers by units, ranked with `dense_rank`.
