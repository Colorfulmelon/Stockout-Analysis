"""清洗 FreshRetailNet-50K。运行 python -m pip install duckdb 后执行 python 03clean_data.py。

先用 02inspect_data.py 检查原始数据。清洗结果写入 data/cleaned.duckdb。
"""

from importlib import import_module

import duckdb

RAW = import_module("01download_data").RAW


OUTPUT = RAW.parent / "cleaned.duckdb"
CATEGORIES = ["management_group_id", "first_category_id", "second_category_id", "third_category_id"]
KEY = "store_id, product_id, dt"
MEASURES = ["discount", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]


def first_row(db, sql):
    return db.execute(sql).fetchall()[0]


def count_checks(db, source, conditions):
    aggregates = ", ".join(f"count(*) FILTER (WHERE {expr})" for expr in conditions.values())
    return dict(zip(conditions, first_row(db, f"SELECT {aggregates} FROM {source}")))


def require_zero(counts, source):
    failures = {name: value for name, value in counts.items() if value}
    if failures:
        raise ValueError(f"{source} 校验未通过（计数可能重叠）：{failures}")


def validate_ranges(db, source):
    # 这里只检查 02inspect_data.py 尚未覆盖的范围和格式。
    checks = {f"nonfinite.{c}": f"NOT isfinite({c})" for c in MEASURES}
    nonnegative = ["city_id", "store_id", "product_id", *CATEGORIES,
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
    })
    counts = count_checks(db, source, checks)
    require_zero(counts, source)
    return counts


def clean_split(db, split, report):
    source = f"raw_{split}"
    path = RAW / f"{split}.parquet"
    db.read_parquet(str(path)).create_view(source, replace=True)
    counts = validate_ranges(db, source)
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
    # 折扣异常的记录整行排除，品类映射也只使用保留的记录。
    db.execute(f"""
        CREATE TEMP VIEW valid_{split} AS
        SELECT * FROM {clean_source} WHERE discount > 0 AND discount <= 1
    """)
    db.execute(f"""
        CREATE OR REPLACE TABLE {split} AS
        SELECT * EXCLUDE ({excluded}) REPLACE (CAST(dt AS DATE) AS dt)
        FROM valid_{split}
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
            SELECT {fields} FROM valid_train UNION SELECT {fields} FROM valid_eval
        """)
        products, paths = first_row(db, "SELECT count(DISTINCT product_id), count(*) FROM product_categories")
        require_zero({"extra_category_paths": paths - products}, "product_categories")
        report.append(("all", "products_with_category_path", products))
        # 兼容旧数据库，移除已停用的销量阈值表。
        db.execute("DROP TABLE IF EXISTS sku_sales_p99")
        db.execute("CREATE OR REPLACE TABLE quality_report (split VARCHAR, metric VARCHAR, value BIGINT)")
        db.executemany("INSERT INTO quality_report VALUES (?, ?, ?)", report)
        # 输入视图只用于当前清洗，交付的数据库可以独立移动。
        for split in ("train", "eval"):
            db.execute(f"DROP VIEW valid_{split}")
            db.execute(f"DROP VIEW IF EXISTS dedup_{split}")
            db.execute(f"DROP VIEW raw_{split}")
        db.execute("COMMIT")

    for split, metric, value in report:
        if value or metric == "exact_duplicates_removed":
            print(f"{split:5}  {metric:36} {value:>12,}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
