"""检查原始数据和缺货现象：先运行下载脚本，再运行 python 02inspect_data.py。"""

from importlib import import_module

import duckdb

RAW = import_module("01download_data").RAW


def inspect_split(db, name):
    """查看一个原始文件的规模、缺失值和需要复核的异常。"""
    path = RAW / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(f"找不到 {path}，请先运行 python 01download_data.py")
    db.read_parquet(str(path)).create_view(name)
    total, start, end, cities, stores, products, keys = db.execute(f"""
        SELECT count(*), min(dt), max(dt), count(DISTINCT city_id),
               count(DISTINCT store_id), count(DISTINCT product_id),
               count(DISTINCT (store_id, product_id, dt))
        FROM {name}
    """).fetchall()[0]
    print(f"\n=== {name} 数据概况 ===")
    print(f"记录数: {total:,}；日期: {start} 至 {end}")
    print(f"城市: {cities}；门店: {stores}；商品: {products}")
    print(f"预期粒度: 门店 × 商品 × 日期；重复业务键多出的行数: {total - keys:,}")

    print("\n各字段缺失率（数组内部空值另列）:")
    columns = [row[0] for row in db.execute(f"DESCRIBE {name}").fetchall()]
    for column in columns:
        missing = db.execute(f'SELECT count(*) FROM {name} WHERE "{column}" IS NULL').fetchall()[0][0]
        rate = 100 * missing / total if total else 0
        print(f"  {column}: {missing:,} / {total:,} ({rate:.2f}%)")

    # 这是需要复核的规则，不代表所有被标记的记录都一定错误。
    checks = {
        "折扣不在 (0, 1]": "discount IS NOT NULL AND (discount <= 0 OR discount > 1)",
        "日销量为负或非有限值": "sale_amount IS NOT NULL AND (sale_amount < 0 OR NOT isfinite(sale_amount))",
        "小时销量长度不是 24 或含空值": "hours_sale IS NOT NULL AND (len(hours_sale) <> 24 OR list_count(hours_sale) <> len(hours_sale))",
        "小时缺货状态长度不是 24 或含空值": "hours_stock_status IS NOT NULL AND (len(hours_stock_status) <> 24 OR list_count(hours_stock_status) <> len(hours_stock_status))",
        "小时缺货状态含非 0/1": "len(list_filter(hours_stock_status, lambda x: x NOT IN (0, 1))) > 0",
        "缺货小时数与小时状态不一致": "list_sum(hours_stock_status[7:22]) <> stock_hour6_22_cnt",
        "小时销量与日销量不一致": "abs(list_sum(hours_sale) - sale_amount) > 1e-8 * greatest(1, abs(sale_amount))",
    }
    print("\n异常或待复核记录数（各项可能重叠）:")
    for label, condition in checks.items():
        count = db.execute(f"SELECT count(*) FROM {name} WHERE {condition}").fetchall()[0][0]
        print(f"  {label}: {count:,}")


def inspect_stockouts(db):
    """用训练集普通日观察缺货覆盖范围和各城市的小时新发高峰。"""
    # 与项目已有缺货高峰分析保持一致。只使用结构正常的小时状态。
    db.execute("""
        CREATE TEMP VIEW normal AS
        SELECT city_id, store_id, product_id, dt, hours_stock_status AS status
        FROM train
        WHERE discount > 0 AND discount <= 1 AND holiday_flag = 0 AND activity_flag = 0
          AND city_id IS NOT NULL AND store_id IS NOT NULL AND product_id IS NOT NULL AND dt IS NOT NULL
          AND len(hours_stock_status) = 24 AND list_count(hours_stock_status) = 24
          AND len(list_filter(hours_stock_status, lambda x: x NOT IN (0, 1))) = 0
    """)
    total, days, cities, affected, affected_cities = db.execute("""
        SELECT count(*), count(DISTINCT dt), count(DISTINCT city_id),
               countif(list_sum(status[7:22]) > 0),
               count(DISTINCT city_id) FILTER (WHERE list_sum(status[7:22]) > 0)
        FROM normal
    """).fetchall()[0]
    print("\n=== 缺货现象：训练集普通日 ===")
    print("普通日：非节假日且无活动；保留 0 < discount <= 1、小时状态有效的记录。")
    print(f"有效记录: {total:,}；日期数: {days}；城市数: {cities}")
    if not total:
        print("没有符合条件的记录，无法计算缺货指标。")
        return
    print(f"06:00–22:00 至少缺货一次的门店-商品日: {affected:,} / {total:,} ({100 * affected / total:.2f}%)")
    print(f"观察到缺货的城市: {affected_cities} / {cities}")

    # DuckDB 的数组下标从 1 开始：小时 h 对应 status[h+1]。
    hourly = []
    for hour in range(7, 22):
        results = db.execute(f"""
            SELECT city_id, countif(status[{hour}] = 0) AS eligible,
                   countif(status[{hour}] = 0 AND status[{hour + 1}] = 1) AS starts
            FROM normal GROUP BY city_id ORDER BY city_id
        """).fetchall()
        for city, eligible, starts in results:
            hourly.append((city, hour, eligible, starts))

    print("\n新发缺货率 = 上一小时有货、本小时缺货的记录数 / 上一小时有货的记录数。")
    print("统计 07:00–22:00；跨日期按记录数加权，并列峰值全部展示。")
    print("城市 | 新发缺货率峰值时段 | 峰值 | 分子 / 分母")
    for city in sorted({row[0] for row in hourly}):
        rows = [row for row in hourly if row[0] == city and row[2] > 0]
        if not rows:
            print(f"{city} | 无有效分母")
            continue
        best = max(rows, key=lambda row: row[3] / row[2])
        for _, hour, eligible, starts in rows:
            if starts * best[2] == best[3] * eligible:
                print(f"{city} | {hour:02d}:00–{hour+1:02d}:00 | {100 * starts / eligible:.2f}% | {starts:,} / {eligible:,}")

    print("\n库存过多不能仅凭缺货状态或销量判断；还需要库存余额、报损及成本等数据。")
    print("缺货高峰可用于安排补货决策时间。判断补货是否划算，还需考虑到货时间、同类替代和调货成本。")


def main():
    with duckdb.connect() as db:
        for split in ("train", "eval"):
            inspect_split(db, split)
        inspect_stockouts(db)


if __name__ == "__main__":
    main()
