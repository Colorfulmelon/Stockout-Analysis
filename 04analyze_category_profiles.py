"""用普通日训练数据比较一级品类和同类 SKU 的分小时新发缺货率。"""

from collections import Counter, defaultdict
from statistics import correlation, median

from importlib import import_module

import duckdb

OUTPUT = import_module("03clean_data").OUTPUT


HOURS = range(7, 22)
MIN_OBS = 100  # 对比曲线时，各小时均需有足够的在险观测


def load_counts(db):
    # 将训练期按自然日平分，后半段只用于检验前半段的曲线形状。
    cut = db.sql("SELECT min(dt) + ((max(dt)-min(dt)+1)//2)::INT FROM train").fetchall()[0][0]
    db.execute("""
        CREATE TEMP VIEW ordinary AS
        SELECT first_category_id AS cat, product_id AS sku, dt, hours_stock_status AS s
        FROM train JOIN product_categories USING (product_id)
        WHERE holiday_flag=0 AND activity_flag=0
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
    print("普通日各时段新发缺货率，小时为时段起点")
    print("品类 | 门店商品日 | SKU数 | 峰时 | " + " ".join(f"{h:>5}时" for h in HOURS))
    for cat, n, skus in sorted(sizes):
        # 两段的分子、分母分别相加，避免给样本量不同的时段相同权重。
        rates = {}
        for h in HOURS:
            keys = [(cat, None, late, h) for late in (False, True)]
            obs = sum(eligible[k] for k in keys)
            if obs:
                rates[h] = sum(counts[k] for k in keys) / obs
        peak = max(rates.values(), default=None)
        peaks = "/".join(str(h) for h in rates if rates[h] == peak)
        curve = " ".join(f"{rates[h]:6.2%}" if h in rates else "     —" for h in HOURS)
        print(f"{cat:4} | {n:10,} | {skus:5} | {peaks or '—':4} | {curve}")

    print(f"\n以 {cut} 为后半段起点，每小时至少 {MIN_OBS} 条有效观测")
    print("品类 | 可比SKU数 | 同类相关中位数 | 全品类相关中位数")
    for cat, _, _ in sorted(sizes):
        pairs = comparisons[cat]
        if pairs:
            peers, pooled = zip(*pairs)
            print(f"{cat:4} | {len(pairs):9} | {median(peers):14.3f} | {median(pooled):16.3f}")
        else:
            print(f"{cat:4} |         0 | — | —")
    pairs = [p for part in comparisons.values() for p in part]
    summary = (f"共 {len(pairs)} 个 SKU 可比较。同类相关系数中位数 {median(a for a,b in pairs):.3f}，"
               f"全品类为 {median(b for a,b in pairs):.3f}。其中 {sum(a>b for a,b in pairs)} 个 SKU 的同类曲线更接近。"
               if pairs else "没有符合样本量条件的 SKU。")
    print(summary)


if __name__ == "__main__":
    main()
