"""Run after download_data.py. Requires DuckDB (python -m pip install duckdb)."""

from html import escape
from pathlib import Path

import duckdb

from download_data import RAW, SOURCE


def table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(str(h))}</th>" for h in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def detail(row, expanded):
    statuses, sales = row["hours_stock_status"], row["hours_sale"]
    if len(statuses) != 24 or len(sales) != 24 or set(statuses) - {0, 1}:
        raise ValueError("Unexpected hourly arrays")
    count = sum(statuses[6:22])
    if count != row["stock_hour6_22_cnt"]:
        raise ValueError("Hourly flags disagree with the published daily count")
    summary = (f'{str(row["dt"])[:10]}　门店 {row["store_id"]}　商品 {row["product_id"]}'
               f'　｜　6–22 时缺货 {count} 小时')
    hierarchy = " › ".join(str(row[k]) for k in (
        "management_group_id", "first_category_id", "second_category_id",
        "third_category_id", "product_id"))
    hours = [
        (f"{h:02d}:00–{h+1:02d}:00", sales[h], statuses[h],
         "缺货" if statuses[h] else "有货", "计入" if 6 <= h < 22 else "时段外")
        for h in range(24)
    ]
    return (f"<details{' open' if expanded else ''}><summary>{escape(summary)}</summary>"
            f"<p>城市 {row['city_id']}　｜　管理组 › 一级 › 二级 › 三级 › 商品：{escape(hierarchy)}</p>"
            + table(["小时", "归一化销量", "缺货标记", "状态", "6–22 时统计"], hours)
            + "<details><summary>查看本条全部原始字段</summary>"
            + table(["字段", "原始值"], row.items()) + "</details></details>")


def records(db, query, parameters=()):
    cursor = db.execute(query, parameters)
    names = [field[0] for field in cursor.description]
    return [dict(zip(names, values)) for values in cursor.fetchall()]


def main():
    db = duckdb.connect()
    overview = []
    for split in ("train", "eval"):
        path = RAW / f"{split}.parquet"
        if not path.exists():
            raise SystemExit("Run download_data.py first.")
        db.read_parquet(str(path)).create_view(split)
        overview.append((split, *db.execute(f"""
            SELECT count(*), min(dt), max(dt), count(DISTINCT city_id),
                   count(DISTINCT store_id), count(DISTINCT product_id)
            FROM {split}
        """).fetchall()[0]))
    # Choose a real partial-stockout day so both states can be inspected.
    anchor = records(db, """
        SELECT * FROM train WHERE stock_hour6_22_cnt BETWEEN 1 AND 15
        ORDER BY dt, store_id, product_id LIMIT 1
    """)[0]
    store, sku, day = anchor["store_id"], anchor["product_id"], anchor["dt"]
    groups = [
        ("同一门店、同一商品，观察日期变化", [anchor] + records(db, """
            SELECT * FROM train WHERE store_id = ? AND product_id = ? AND dt > ?
            ORDER BY dt LIMIT 3""", (store, sku, day))),
        ("同店同日，比较其他商品", records(db, """
            SELECT * FROM train WHERE store_id = ? AND dt = ? AND product_id <> ?
            ORDER BY product_id LIMIT 5""", (store, day, sku))),
        ("同一商品同日，比较其他门店", records(db, """
            SELECT * FROM train WHERE product_id = ? AND dt = ? AND store_id <> ?
            ORDER BY store_id LIMIT 5""", (sku, day, store))),
    ]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>FreshRetailNet-50K 数据检查</title><style>
    *{box-sizing:border-box}body{max-width:1040px;margin:36px auto;padding:0 18px 48px;
    font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;color:#15382e;background:#fafcfb}
    h1{font-size:30px}h2{margin:32px 0 10px;font-size:21px}a{color:#086647}
    details{background:white;margin:7px 0;border:1px solid #cedfd8;border-radius:7px;padding:8px 14px}
    summary{cursor:pointer;font-weight:600}.scroll{overflow:auto;margin:8px 0}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    th,td{text-align:left;padding:5px 12px;border-bottom:1px solid #deebe5}
    th{background:#e2efe9}td:last-child{overflow-wrap:anywhere}tr:nth-child(even){background:#f6faf8}
    </style><main><h1>FreshRetailNet-50K 数据检查</h1><h2>原始文件概况</h2>"""
    html += table(["数据集", "日记录数", "开始日期", "结束日期", "城市数", "门店数", "商品数"], overview)
    html += ("<p>一条日记录对应一家门店的一种商品。下面从训练集选取一个部分时段缺货的例子，"
             "并列出相关记录供对照。点击日期可查看逐小时销量和状态，表格下方可展开全部原始字段。"
             "这些定向选取的例子仅用于理解字段。</p>")
    for index, (title, rows) in enumerate(groups):
        html += f"<h2>{title}</h2>"
        html += "".join(detail(row, index == 0 and i == 0) for i, row in enumerate(rows))
        if not rows:
            html += "<p>训练集中没有满足此对照条件的记录。</p>"
    html += f'<p>数据来源：<a href="{SOURCE}">Dingdong-Inc / FreshRetailNet-50K</a>（CC BY 4.0）</p></main>'
    output = Path(__file__).with_name("data_preview.html")
    output.write_text(html, encoding="utf-8")
    print(output)
    for entry in overview:
        print(entry)


if __name__ == "__main__":
    main()
