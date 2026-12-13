"""构建门店品类样本、事件标签和模型输入。"""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
VALID_FROM = "2024-06-05"
GROUPS = ["city_id", "category", "weekday"]
HISTORY = ["week_rate", "four_week_rate"]
BASE = HISTORY + ["three_day_rate"]
STOCK = ["log_eligible", "out_share_15", "onset_share_15"]
SALES = ["sales_15", "sales_13_15"]
DURATION = ["mean_stockout_hours_06_16"]
FEATURE_SETS = {
    "A": BASE,
    "B": BASE + DURATION,
    "C": BASE + STOCK,
    "D": BASE + SALES,
    "E": BASE + STOCK + SALES,
    "F": BASE + STOCK + SALES + DURATION,
}


def samples(db, event_percent, *, include_eval=False):
    # 数组从 1 开始。最后一个已完成小时是 15:00–16:00（下标 16）。
    source = "(SELECT * FROM train UNION ALL BY NAME SELECT * FROM eval)" if include_eval else "train"
    frame = db.sql(f"""
        WITH sku AS (
            SELECT dt, store_id, city_id, first_category_id AS category,
                   hours_stock_status[16] = 0 AS eligible,
                   hours_stock_status[15] = 0 AS available_14,
                   list_sum(hours_stock_status[7:16]) AS stockout_hours,
                   hours_sale[16] AS last_sales,
                   (hours_sale[14]+hours_sale[15])/2 AS prior_sales,
                   greatest(hours_stock_status[17], hours_stock_status[18]) AS future_out
            FROM {source} AS records JOIN product_categories USING (product_id)
            WHERE activity_flag=0 AND holiday_flag=0
        ), daily AS (
            SELECT dt, store_id, city_id, category, isodow(dt) AS weekday,
                   countif(eligible) AS n, countif(eligible AND future_out=1) AS y,
                   ln(1+countif(eligible)) AS log_eligible,
                   avg(stockout_hours) AS mean_stockout_hours_06_16,
                   avg((NOT eligible)::INT) AS out_share_15,
                   countif(available_14 AND NOT eligible)/nullif(countif(available_14),0) AS onset_share_15,
                   avg(last_sales) FILTER (WHERE eligible) AS sales_15,
                   avg(prior_sales) FILTER (WHERE eligible) AS sales_13_15
            FROM sku GROUP BY dt, store_id, city_id, category HAVING countif(eligible)>0
        )
        SELECT *, sum(y) OVER w3 / sum(n) OVER w3 AS three_day_rate,
                  sum(y) OVER w7 / sum(n) OVER w7 AS week_rate,
                  sum(y) OVER w28 / sum(n) OVER w28 AS four_week_rate
        FROM daily
        WINDOW w3 AS (PARTITION BY store_id,category ORDER BY dt
                      RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING),
               w7 AS (PARTITION BY store_id,category,weekday ORDER BY dt
                      RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING),
               w28 AS (PARTITION BY store_id,category,weekday ORDER BY dt
                       RANGE BETWEEN INTERVAL 28 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING)
        ORDER BY dt, store_id, category
    """).df()
    # n 是预警前有货的商品数，y 是其中随后两小时发生缺货的商品数。
    assert frame.n.gt(0).all() and frame.y.between(0, frame.n).all()
    assert not frame.duplicated(["dt", "store_id", "category"]).any()
    frame["event"] = frame.y * 100 >= event_percent * frame.n
    return frame


def schema(train, numeric):
    # 缺历史与真实零风险分开编码。标准化参数仅来自拟合段。
    return {
        "levels": {c: sorted(int(v) for v in train[c].unique()) for c in GROUPS},
        "numeric": {c: [float(train[c].mean()), float(train[c].std() or 1)] for c in numeric},
        "missing_indicators": [c for c in numeric if train[c].isna().any()],
    }


def design(frame, spec):
    columns = [np.ones(len(frame))]
    for c, levels in spec["levels"].items():
        columns.extend((frame[c] == v).to_numpy() for v in levels[1:])
    for c, (mean, scale) in spec["numeric"].items():
        columns.append(((frame[c].fillna(mean) - mean) / scale).to_numpy())
    columns.extend(frame[c].isna().to_numpy() for c in spec["missing_indicators"])
    return np.column_stack(columns)
