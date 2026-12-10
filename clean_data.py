"""清洗 FreshRetailNet-50K。运行 python -m pip install duckdb 后执行 python clean_data.py。

输出 data/cleaned.duckdb，内含 train、eval、product_categories、quality_report
以及 sku_sales_p99（仅根据训练集计算）。原始 Parquet 用作只读输入。
"""

import duckdb

from download_data import RAW


OUTPUT = RAW.parent / "cleaned.duckdb"
CATEGORIES = ["management_group_id", "first_category_id", "second_category_id", "third_category_id"]
KEY = "store_id, product_id, dt"
MEASURES = ["sale_amount", "discount", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]


def first_row(db, sql):
    return db.execute(sql).fetchall()[0]


def count_checks(db, source, conditions):
    aggregates = ", ".join(f"count(*) FILTER (WHERE {expr})" for expr in conditions.values())
    return dict(zip(conditions, first_row(db, f"SELECT {aggregates} FROM {source}")))


def require_zero(counts, source):
    failures = {name: value for name, value in counts.items() if value}
    if failures:
        raise ValueError(f"{source} 校验未通过（计数可能重叠）：{failures}")


def validate_rows(db, source, columns):
    # 标量和整列数组缺失，与数组内部的空元素分别计数。
    checks = {f"missing.{c}": f"{c} IS NULL" for c in columns}
    checks.update({f"nonfinite.{c}": f"NOT isfinite({c})" for c in MEASURES})
    nonnegative = ["city_id", "store_id", "product_id", *CATEGORIES, "sale_amount",
                   "discount", "precpt", "avg_wind_level"]
    checks.update({f"negative.{c}": f"{c} < 0" for c in nonnegative})
    checks.update({
        "invalid.date": "try_cast(dt AS DATE) IS NULL OR dt <> strftime(try_cast(dt AS DATE), '%Y-%m-%d')",
        "invalid.avg_humidity": "avg_humidity NOT BETWEEN 0 AND 100",
        "invalid.stock_count": "stock_hour6_22_cnt NOT BETWEEN 0 AND 16",
        "invalid.holiday": "holiday_flag NOT IN (0, 1)",
        "invalid.activity": "activity_flag NOT IN (0, 1)",
        "negative.hourly_sales": "list_min(hours_sale) < 0",
        "nonfinite.hourly_sales": "len(list_filter(hours_sale, lambda x: NOT isfinite(x))) > 0",
        "invalid.hourly_stock": "len(list_filter(hours_stock_status, lambda x: x NOT IN (0, 1))) > 0",
        # DuckDB 的列表下标从 1 起，闭区间 [7:22] 对应 06:00 至 22:00 前。
        "inconsistent.stock_count": "list_sum(hours_stock_status[7:22]) <> stock_hour6_22_cnt",
        "inconsistent.sales_total": "abs(list_sum(hours_sale) - sale_amount) > 1e-8 * greatest(1, abs(sale_amount))",
    })
    for col in ("hours_sale", "hours_stock_status"):
        checks[f"wrong_length.{col}"] = f"len({col}) <> 24"
        checks[f"missing_element.{col}"] = f"list_count({col}) <> len({col})"
    counts = count_checks(db, source, checks)
    require_zero(counts, source)
    return counts


def clean_split(db, split, report):
    source = f"raw_{split}"
    path = RAW / f"{split}.parquet"
    db.read_parquet(str(path)).create_view(source, replace=True)
    columns = [row[0] for row in db.execute(f"DESCRIBE {source}").fetchall()]
    counts = validate_rows(db, source, columns)
    rows, keys = first_row(db, f"SELECT count(*), count(DISTINCT ({KEY})) FROM {source}")
    clean_source = source
    if rows > keys:
        # 仅移除所有字段完全一致的重复行；同一业务键的不同观测需要单独判断。
        clean_source = f"dedup_{split}"
        db.execute(f"CREATE TEMP VIEW {clean_source} AS SELECT DISTINCT * FROM {source}")
        distinct_rows = first_row(db, f"SELECT count(*) FROM {clean_source}")[0]
        require_zero({"conflicting_key_excess_rows": distinct_rows - keys}, split)

    excluded = ", ".join(CATEGORIES)
    discount_removals = count_checks(db, clean_source, {
        "removed.discount_zero": "discount = 0",
        "removed.discount_above_one": "discount > 1",
    })
    db.execute(f"""
        CREATE OR REPLACE TABLE {split} AS
        SELECT * EXCLUDE ({excluded}) REPLACE (CAST(dt AS DATE) AS dt)
        FROM {clean_source} WHERE discount > 0 AND discount <= 1
    """)
    clean_rows = first_row(db, f"SELECT count(*) FROM {split}")[0]
    if clean_rows + sum(discount_removals.values()) != keys:
        raise ValueError(f"{split} 剔除量与输出行数不一致")
    counts.update(input_rows=rows, output_rows=clean_rows, exact_duplicates_removed=rows-keys)
    counts.update(discount_removals)
    counts["missing_dates_within_series"] = first_row(db, f"""
        SELECT coalesce(sum(span - days), 0) FROM (
            SELECT max(dt) - min(dt) + 1 AS span, count(*) AS days
            FROM {split} GROUP BY store_id, product_id
        )
    """)[0]
    report.extend((split, name, count) for name, count in counts.items())


def main():
    report = []
    # 所有结果在同一事务中发布。校验失败或写入中断时，上一次完成的结果仍可使用。
    with duckdb.connect(str(OUTPUT)) as db:
        db.execute("BEGIN TRANSACTION")
        for split in ("train", "eval"):
            print(f"Checking {split} ...", flush=True)
            clean_split(db, split, report)

        last_train, first_eval = first_row(db, "SELECT (SELECT max(dt) FROM train), (SELECT min(dt) FROM eval)")
        if last_train is None or first_eval is None or last_train >= first_eval:
            raise ValueError("需要非空且日期先后分离的训练集与评估集")

        fields = ", ".join(["product_id", *CATEGORIES])
        db.execute(f"""
            CREATE OR REPLACE TABLE product_categories AS
            SELECT {fields} FROM raw_train UNION SELECT {fields} FROM raw_eval
        """)
        products, paths = first_row(db, "SELECT count(DISTINCT product_id), count(*) FROM product_categories")
        require_zero({"extra_category_paths": paths - products}, "product_categories")
        report.append(("all", "products_with_category_path", products))
        # 上尾只用于定位待复核记录，保留原销量。相同 SKU 的门店和日期共享一个训练期阈值。
        db.execute("""
            CREATE OR REPLACE TABLE sku_sales_p99 AS
            SELECT product_id, quantile_cont(sale_amount, 0.99) AS p99
            FROM train GROUP BY product_id
        """)
        for split in ("train", "eval"):
            high, unknown = first_row(db, f"""
                SELECT count(*) FILTER (WHERE sale_amount > p99), count(*) FILTER (WHERE p99 IS NULL)
                FROM {split} LEFT JOIN sku_sales_p99 USING (product_id)
            """)
            report.extend([(split, "review.sales_above_sku_train_p99", high),
                           (split, "review.no_sku_train_threshold", unknown)])
        db.execute("CREATE OR REPLACE TABLE quality_report (split VARCHAR, metric VARCHAR, value BIGINT)")
        db.executemany("INSERT INTO quality_report VALUES (?, ?, ?)", report)
        # 输入视图只用于当前清洗，交付的数据库可以独立移动。
        for split in ("train", "eval"):
            db.execute(f"DROP VIEW IF EXISTS dedup_{split}")
            db.execute(f"DROP VIEW raw_{split}")
        db.execute("COMMIT")

    for split, metric, value in report:
        if value or metric == "exact_duplicates_removed":
            print(f"{split:5}  {metric:36} {value:>12,}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
