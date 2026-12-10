"""16 时门店品类预警。依赖 duckdb、pandas、numpy。仅使用官方 train。"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from clean_data import OUTPUT


ROOT = Path(__file__).resolve().parent
VALID_FROM = "2024-06-05"
GROUPS = ["city_id", "category", "weekday"]
HISTORY = ["week_rate", "four_week_rate"]
CURRENT = ["log_eligible", "out_share_15", "onset_share_15", "sales_15", "sales_13_15"]
DURATION = "mean_stockout_hours_06_16"


def samples(db, *, include_eval=False):
    # 数组从 1 开始。最后一个已完成小时是 15:00–16:00（下标 16）。
    source = "(SELECT * FROM train UNION ALL BY NAME SELECT * FROM eval)" if include_eval else "train"
    return db.sql(f"""
        WITH sku AS (
            SELECT dt, store_id, city_id, first_category_id AS category,
                   hours_stock_status[16] = 0 AS eligible,
                   hours_stock_status[15] = 0 AS available_14,
                   list_sum(hours_stock_status[7:16]) AS stockout_hours_06_16,
                   greatest(hours_stock_status[17], hours_stock_status[18]) AS future_out,
                   hours_sale[16] AS last_sales, (hours_sale[14]+hours_sale[15])/2 AS prior_sales
            FROM {source} AS records JOIN product_categories USING (product_id)
            WHERE activity_flag=0 AND holiday_flag=0 AND discount > 0 AND discount <= 1
        ), daily AS (
            SELECT dt, store_id, city_id, category, isodow(dt) AS weekday,
                   countif(eligible) AS n, countif(eligible AND future_out=1) AS y,
                   ln(1+countif(eligible)) AS log_eligible,
                   avg(stockout_hours_06_16) AS mean_stockout_hours_06_16,
                   avg((NOT eligible)::INT) AS out_share_15,
                   countif(available_14 AND NOT eligible) / nullif(countif(available_14),0) AS onset_share_15,
                   avg(last_sales) FILTER (WHERE eligible) AS sales_15,
                   avg(prior_sales) FILTER (WHERE eligible) AS sales_13_15
            FROM sku GROUP BY dt, store_id, city_id, category HAVING countif(eligible)>0
        )
        SELECT *, sum(y) OVER w7 / sum(n) OVER w7 AS week_rate,
                  sum(y) OVER w28 / sum(n) OVER w28 AS four_week_rate
        FROM daily
        WINDOW w7 AS (PARTITION BY store_id,category,weekday ORDER BY dt
                      RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING),
               w28 AS (PARTITION BY store_id,category,weekday ORDER BY dt
                       RANGE BETWEEN INTERVAL 28 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING)
        ORDER BY dt, store_id, category
    """).df()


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


def probability(x, coef):
    return 1 / (1 + np.exp(-np.clip(x @ coef, -35, 35)))


def fit(x, y, n):
    # 分组二项逻辑回归：每条记录有 n 个候选 SKU，其中 y 个缺货。
    coef = np.zeros(x.shape[1])
    coef[0] = np.log(y.sum() / (n.sum()-y.sum()))
    ridge = np.eye(len(coef))
    ridge[0, 0] = 0
    def loss(beta):
        z = x @ beta
        return (n*np.logaddexp(0, z) - y*z).sum() + .5 * beta @ ridge @ beta
    for _ in range(60):
        p = probability(x, coef)
        gradient = x.T @ (n*p-y) + ridge @ coef
        hessian = x.T @ ((n*p*(1-p))[:, None]*x) + ridge
        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-6:
            return coef
        before = loss(coef)
        while loss(coef-step) > before + 1e-8:
            step *= .5
        coef -= step
    raise RuntimeError("Logistic regression did not converge")


def evaluate(frame, scores):
    y, n = frame.y.to_numpy(), frame.n.to_numpy()
    p = np.clip(scores, 1e-7, 1-1e-7)
    brier = (y*(1-p)**2 + (n-y)*p**2).sum() / n.sum()
    # 按预测比例选两个品类，并列时按品类编码升序；仅统计有至少三个可选品类的门店日。
    candidates = frame.assign(score=scores)
    keys = ["store_id", "dt"]
    candidates = candidates[candidates.groupby(keys).category.transform("size") >= 3]
    ordered = candidates.sort_values(["score","category"], ascending=[False,True])
    picked = ordered.groupby(keys).head(2)
    return dict(rows=len(frame), sku_exposures=int(n.sum()), brier=float(brier),
                store_days=len(picked)//2, picks=len(picked), hits=int(picked.y.sum()),
                capture=float(picked.y.sum()/candidates.y.sum()), empty=float((picked.y==0).mean()))


def main():
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        data = samples(db)
    assert data.y.between(0, data.n).all() and data.n.gt(0).all()
    assert data[DURATION].between(0, 10).all()
    assert not data.duplicated(["dt","store_id","category"]).any()
    train = data.loc[data.dt < pd.Timestamp(VALID_FROM)]
    valid = data.loc[data.dt >= pd.Timestamp(VALID_FROM)]
    common = valid.week_rate.notna()
    print("fit / validation rows and observed days:", len(train), len(valid),
          train.dt.nunique(), valid.dt.nunique(), flush=True)
    metrics = {"comparable": {}, "full_validation": {}}
    for label, field in [("last_week","week_rate"), ("four_weeks","four_week_rate")]:
        metrics["comparable"][label] = evaluate(valid[common], valid.loc[common, field].to_numpy())
    models = {}
    for label, features in [("context_history", HISTORY),
                            ("context_history_duration", HISTORY+[DURATION]),
                            ("context_history_stock", HISTORY+CURRENT[:3]),
                            ("context_history_sales", HISTORY+CURRENT[3:]),
                            ("context_history_intraday", HISTORY+CURRENT),
                            ("context_history_intraday_duration", HISTORY+CURRENT+[DURATION])]:
        spec = schema(train, features)
        coef = fit(design(train, spec), train.y.to_numpy(), train.n.to_numpy())
        models[label] = {"schema":spec, "coefficients":coef.tolist()}
        score = probability(design(valid, spec), coef)
        metrics["comparable"][label] = evaluate(valid[common], score[common])
        metrics["full_validation"][label] = evaluate(valid, score)
    scores = metrics["full_validation"]
    selected = {"risk_estimate": min(models, key=lambda k: scores[k]["brier"]),
                "inspection_list": min(models, key=lambda k: (scores[k]["empty"], -scores[k]["capture"]))}
    output = {"target":"16:00–18:00 incidence among SKUs available in 15:00–16:00",
              "validation_from":VALID_FROM,"fit_rows":len(train),"validation_rows":len(valid),
              "selected":selected,"models":models,"validation":metrics}
    dest = ROOT/"data"/"category_model.json"
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2), selected)


if __name__ == "__main__":
    main()
