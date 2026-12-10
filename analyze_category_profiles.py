"""用普通日训练数据比较一级品类和同类 SKU 的分小时新发缺货率。"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, median

import duckdb

from clean_data import OUTPUT


HOURS = range(7, 22)
MIN_OBS = 100  # 对比曲线时，各小时均需有足够的在险观测


def load_counts(db):
    # 将训练期按自然日平分，后半段只用于检验前半段的曲线形状。
    cut = db.sql("SELECT min(dt) + ((max(dt)-min(dt)+1)//2)::INT FROM train").fetchall()[0][0]
    db.execute("""
        CREATE TEMP VIEW ordinary AS
        SELECT first_category_id AS cat, product_id AS sku, dt, hours_stock_status AS s
        FROM train JOIN product_categories USING (product_id)
        WHERE holiday_flag=0 AND activity_flag=0 AND discount > 0 AND discount <= 1
    """)
    sizes = db.sql("SELECT cat, count(*), count(DISTINCT sku) FROM ordinary GROUP BY cat").fetchall()
    # 计数顺序为新发次数、上小时有货的次数；数组从 1 起编号。
    counts = Counter()
    eligible = Counter()
    for h in HOURS:
        for cat, sku, late, starts, obs in db.execute(f"""
            SELECT cat, sku, dt >= ? AS late,
                   countif(s[{h}]=0 AND s[{h+1}]=1), countif(s[{h}]=0)
            FROM ordinary GROUP BY cat, sku, late
        """, [cut]).fetchall():
            for key in [(cat, sku, late, h), (cat, None, late, h), (None, None, late, h)]:
                counts[key] += starts
                eligible[key] += obs
    return cut, sizes, counts, eligible


def compare_peers(counts, eligible):
    comparisons = defaultdict(list)
    for cat, sku in {(c, s) for c, s, _, _ in eligible if s is not None}:
        actual, peers, pooled = [], [], []
        for h in HOURS:
            own = (cat, sku, False, h)
            future = (cat, sku, True, h)
            group = (cat, None, False, h)
            total = (None, None, False, h)
            peer_n = eligible[group] - eligible[own]
            if min(eligible[future], peer_n) < MIN_OBS:
                break
            actual.append(counts[future] / eligible[future])
            peers.append((counts[group] - counts[own]) / peer_n)
            pooled.append((counts[total] - counts[own]) / (eligible[total] - eligible[own]))
        if len(actual) == len(HOURS) and all(min(v) < max(v) for v in (actual, peers, pooled)):
            comparisons[cat].append((correlation(actual, peers), correlation(actual, pooled)))
    return comparisons


def main():
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        cut, sizes, counts, eligible = load_counts(db)
    comparisons = compare_peers(counts, eligible)
    rows = []
    for cat, n, skus in sizes:
        cells, profile = [], []
        for h in HOURS:
            keys = [(cat, None, late, h) for late in (False, True)]
            obs = sum(eligible[k] for k in keys)
            starts = sum(counts[k] for k in keys)
            rate = starts/obs if obs else None
            profile.append(rate)
            if rate is None:
                cells.append("<td>—</td>")
            else:
                shade = max(38, 97 - rate*360)
                cells.append(f'<td style="background:hsl(162,40%,{shade:.1f}%);color:{"white" if shade < 50 else "#132f28"}" '
                             f'title="{starts:,} / {obs:,}">{rate:.1%}</td>')
        valid = [r for r in profile if r is not None]
        peaks = "/".join(str(h) for h, r in zip(HOURS, profile) if r is not None and r == max(valid))
        pairs = comparisons[cat]
        stats = [f"{median(a for a,b in pairs):.2f}", f"{median(b for a,b in pairs):.2f}"] if pairs else ["—", "—"]
        head = [cat, f"{n:,}", skus, peaks or "—"]
        tail = [len(pairs), *stats]
        rows.append((cat, "<tr>" + "".join(f"<td>{v}</td>" for v in head) + "".join(cells)
                     + "".join(f"<td>{v}</td>" for v in tail) + "</tr>"))
        print(cat, n, skus, peaks, round(max(valid)*100,2) if valid else None, len(pairs), *stats)
    pairs = [p for part in comparisons.values() for p in part]
    summary = (f"共 {len(pairs)} 个 SKU 可比较。同类相关系数中位数 {median(a for a,b in pairs):.3f}，"
               f"全品类为 {median(b for a,b in pairs):.3f}。其中 {sum(a>b for a,b in pairs)} 个 SKU 的同类曲线更接近。"
               if pairs else "没有符合样本量条件的 SKU。")
    print(cut, summary)
    headings = ["一级品类", "门店–商品日", "SKU 数", "峰时", *[f"{h:02} 时" for h in HOURS],
                "对比 SKU 数", "同类相关", "全品类相关"]
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>一级品类缺货曲线</title>
    <meta name="viewport" content="width=device-width, initial-scale=1"><style>
    body{{margin:24px;font:15px/1.55 system-ui,sans-serif;color:#153b31}}.wrap{{overflow:auto}}
    table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{padding:6px;text-align:right;
    border:1px solid #dde7e2;white-space:nowrap}}th{{background:#e7f1eb}}p{{max-width:90ch}}
    </style><h1>一级品类的日内新发缺货率</h1><p>数据取自训练集普通日。每格为上小时有货、本小时缺货的记录数除以上小时有货记录数。
    数值按门店–商品观测加权。小时为时段起点；悬停可见分子与分母。</p>
    <p>相关系数衡量 15 个时段的曲线形状。用 {cut} 起的单个 SKU 曲线，与此前的同类其他商品曲线、
    全品类其他商品曲线分别比较，每种参照均排除此 SKU。每小时该 SKU 后段及同类参照前段的分母均须至少 {MIN_OBS}。
    表中按 SKU 等权取中位数。{summary}</p><div class="wrap"><table><thead><tr>"""
    html += "".join(f"<th>{h}</th>" for h in headings) + "</tr></thead><tbody>"
    html += "".join(row for _, row in sorted(rows)) + "</tbody></table></div></html>"
    Path(__file__).with_name("category_profiles.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
