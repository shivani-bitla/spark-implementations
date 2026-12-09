from datetime import date

from sales_analytics.job import SALES_SCHEMA
from sales_analytics.transforms import (
    monthly_category_revenue, revenue_by_region, top_products,
)

ROWS = [
    (1, date(2026, 1, 3), "North", "Laptop", "Electronics", 1, 800.0),
    (2, date(2026, 1, 4), "North", "Chair", "Furniture", 2, 100.0),
    (3, date(2026, 1, 5), "South", "Laptop", "Electronics", 1, 800.0),
    (4, date(2026, 2, 1), "South", "Headphones", "Electronics", 5, 40.0),
]


def make_sales(spark):
    return spark.createDataFrame(ROWS, SALES_SCHEMA)


def test_revenue_by_region(spark):
    result = {r.region: (r.total_revenue, r.orders) for r in revenue_by_region(make_sales(spark)).collect()}
    assert result == {"North": (1000.0, 2), "South": (1000.0, 2)}


def test_monthly_share_sums_to_one(spark):
    rows = monthly_category_revenue(make_sales(spark)).collect()
    jan = {r.category: r.share_of_month for r in rows if r.month == "2026-01"}
    assert jan == {"Electronics": 0.889, "Furniture": 0.111}


def test_top_products(spark):
    rows = top_products(make_sales(spark), n=1).collect()
    assert [(r.product, r.units_sold) for r in rows] == [("Headphones", 5)]
