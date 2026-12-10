"""按普通日与城市比较营业时段缺货高峰。运行 python analyze_stockout_peaks.py。"""

import json
from collections import defaultdict
from pathlib import Path

import duckdb

from clean_data import OUTPUT


def peak(hours, numerator, denominator):
    # 返回并列的所有峰值。对比整数比例，避免浮点近似导致遗漏并列。
    best = []
    top, base = 0, 1
    for hour, counts in sorted(hours.items()):
        n, d = counts[numerator], counts[denominator]
        if not d:
            continue
        if not best or n * base > top * d:
            best, top, base = [hour], n, d
        elif n * base == top * d:
            best.append(hour)
    return [best, round(100 * top / base, 3)] if best else [[], None]


def summarize(db):
    db.execute("""
        CREATE TEMP VIEW normal AS SELECT city_id, dt, hours_stock_status AS flags
        FROM train WHERE discount > 0 AND discount <= 1 AND holiday_flag = 0 AND activity_flag = 0
    """)
    # 每次仅取两个相邻小时，先按日和城市聚合，再计算跨日加权比例。
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for h in range(6, 22):
        prior = f"flags[{h}] = 0" if h > 6 else "FALSE"
        rows = db.execute(f"""
            SELECT dt, city_id, count(*), sum(flags[{h+1}]),
                   countif({prior}), countif({prior} AND flags[{h+1}] = 1)
            FROM normal GROUP BY dt, city_id
        """).fetchall()
        for day, city, observed, out, eligible, starts in rows:
            for key in [(str(day), city), (str(day), -1), ("全部日期", city), ("全部日期", -1)]:
                counts = groups[key][h]
                for i, n in enumerate((observed, out, eligible, starts)):
                    counts[i] += n

    results = defaultdict(list)
    for (day, city), hours in sorted(groups.items()):
        results[day].append([city, hours[6][0], peak(hours, 1, 0), peak(hours, 3, 2),
                             peak(hours, 3, 0)])
    return results


def write_report(results):
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>普通日缺货高峰</title><style>
body{max-width:1100px;margin:32px auto;padding:0 18px;color:#183e33;font:16px/1.55 system-ui,sans-serif}
th,td{padding:6px 10px;text-align:right;border-bottom:1px solid #dae6e1}th{background:#def0e8}
table{width:100%;font-variant-numeric:tabular-nums}.wrap{overflow:auto}
select{font:inherit;padding:4px}tbody tr:first-child{font-weight:bold}p{max-width:84ch}
</style><h1>普通日缺货高峰</h1>
<p>训练集，保留 0 &lt; discount ≤ 1、holiday_flag = 0 且 activity_flag = 0 的门店–商品日。
小时为时段起点。全部日期按有效记录数加权；并列高峰全部列出。</p>
<label>观察日期 <select id="day"></select></label>
<div class="wrap"><table><thead><tr><th>城市 ID</th><th>门店–商品日数</th><th>缺货占比峰时</th>
<th>缺货占比</th><th>新发率峰时</th><th>新发缺货率</th><th>新发次数峰时</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p>缺货占比的分母是全部有效记录。新发缺货率的分母是上小时有货的记录，分子是其中本小时转为缺货的记录。
新发次数只计这些转变。缺货占比统计 06–21 时；新发指标统计 07–21 时，以保证上一个小时也在营业窗口内。</p>
<script>const data = DATA;
const day = document.querySelector('#day'), rows = document.querySelector('#rows');
for(const key of ['全部日期', ...Object.keys(data).filter(x=>x!=='全部日期').sort()]){
  day.add(new Option(key,key));
}
function times(peak){return peak[0].map(h=>String(h).padStart(2,'0')+':00').join(' / ') || '—'}
function pct(peak){return peak[1] === null ? '—' : peak[1].toFixed(2)+'%'}
function show(){rows.replaceChildren();for(const [city,n,a,b,c] of data[day.value]){
  const tr=rows.insertRow();
  for(const v of [city===-1?'全部城市':city,n.toLocaleString(),times(a),pct(a),times(b),pct(b),times(c)]){
    tr.insertCell().textContent=v;
  }
}}
day.onchange=show;show();</script></html>"""
    path = Path(__file__).with_name("stockout_peaks.html")
    path.write_text(page.replace("= DATA;", "= " + json.dumps(results, ensure_ascii=False) + ";"), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        results = summarize(db)
    write_report(results)
    for row in results["全部日期"]:
        print(row)
    print("有效日期", len(results) - 1)
