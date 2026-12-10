"""全量重训并回放官方 eval。运行 python final_logistic_eval.py。

依赖 duckdb、joblib、numpy、pandas、scikit-learn。先运行 clean_data.py，
并保留 compare_category_alerts.py 生成的训练期阈值文件。
"""

import json
import warnings

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from compare_category_alerts import evaluate
from train_category_model import HISTORY, OUTPUT, ROOT, design, samples, schema


def metrics(frame, score, threshold):
    result = evaluate(frame.event, frame[score], threshold)
    assert sum(result[k] for k in ("TP", "FP", "FN", "TN")) == len(frame)
    return {"rows": len(frame), **result}


def main():
    folder = ROOT / "data"
    settings = json.loads((folder / "category_alerts_20pct.json").read_text(encoding="utf-8"))
    thresholds = {k: settings["thresholds"][k] for k in ("logistic", "last_week", "four_weeks")}
    event_percent = settings["event_percent"]
    if event_percent != 20 or settings["calibration_choice"] != "logistic":
        raise ValueError("训练阶段配置与冻结的20%事件逻辑回归方案不一致")
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        train_end, eval_start, eval_end = db.sql("""
            SELECT (SELECT max(dt) FROM train), min(dt), max(dt) FROM eval
        """).fetchall()[0]
        if not train_end < eval_start:
            raise ValueError("训练与评估日期重叠")
        frame = samples(db, include_eval=True)
    assert frame.n.gt(0).all() and frame.y.between(0, frame.n).all()
    assert not frame.duplicated(["dt", "store_id", "category"]).any()
    frame["event"] = frame.y * 100 >= event_percent * frame.n
    train = frame[frame.dt < eval_start.isoformat()]
    test = frame[frame.dt >= eval_start.isoformat()].copy()
    spec = schema(train, HISTORY)
    clf = LogisticRegression(max_iter=300)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(design(train, spec), train.event)
    test["logistic_probability"] = clf.predict_proba(design(test, spec))[:, 1]
    scores = {"logistic":"logistic_probability", "last_week":"week_rate", "four_weeks":"four_week_rate"}
    common = test.dropna(subset=HISTORY)
    if common.empty or not np.isfinite(test.logistic_probability).all():
        raise ValueError("缺少可比样本或模型评分无效")
    report = {
        "event_percent":event_percent, "thresholds":thresholds, "train_rows":len(train),
        "train_observed_days":train.dt.nunique(), "official_train_end":train_end.isoformat(),
        "official_eval_dates":[eval_start.isoformat(), eval_end.isoformat()],
        "eval_normal_days":sorted(test.dt.dt.strftime("%Y-%m-%d").unique()),
        "eval_rows":len(test), "common_rows":len(common),
        "common_comparison":{}, "all_available_by_method":{},
    }
    for method, score in scores.items():
        report["common_comparison"][method] = metrics(common, score, thresholds[method])
        available = test.dropna(subset=[score])
        report["all_available_by_method"][method] = metrics(available, score, thresholds[method])
        test[f"alert_{method}"] = (test[score] >= thresholds[method]).astype("boolean").mask(test[score].isna())

    stem = folder / "final_logistic_20pct"
    joblib.dump({"model":clf, "schema":spec, "threshold":thresholds["logistic"],
                 "event_percent":event_percent, "train_end":train_end.isoformat(),
                 "sklearn_version":sklearn.__version__}, stem.with_suffix(".joblib"), compress=3)
    audit = test[["dt","store_id","city_id","category","n","y","event",*scores.values(),
                  *[f"alert_{method}" for method in scores]]]
    with duckdb.connect() as db:
        db.from_df(audit).write_parquet(str(folder / "final_eval_predictions.parquet"))
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
