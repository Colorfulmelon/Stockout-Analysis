"""全量重训，回放官方 eval，输出 16:00 补货候选品类。运行 python 07final_eval.py。

依赖 duckdb、joblib、numpy、pandas、scikit-learn。先运行 03clean_data.py，
并保留 06compare_category_alerts.py 生成的训练期阈值文件。
"""

import json

from importlib import import_module

import duckdb
import joblib
import numpy as np
import sklearn

OUTPUT = import_module("03clean_data").OUTPUT
models = import_module("06compare_category_alerts")
features = import_module("05feature_engineering")


def metrics(frame, score, threshold):
    result = models.evaluate(frame.event, frame[score], threshold)
    assert sum(result[k] for k in ("TP", "FP", "FN", "TN")) == len(frame)
    return {"rows": len(frame), **result}


def main():
    folder = features.ROOT / "data"
    settings = json.loads((folder / "category_alerts_20pct.json").read_text(encoding="utf-8"))
    thresholds = settings["thresholds"]
    choice = settings["calibration_choice"]
    event_percent = settings["event_percent"]
    if event_percent != 20:
        raise ValueError("训练阶段配置与冻结的20%事件方案不一致")
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        train_end, eval_start, eval_end = db.sql("""
            SELECT (SELECT max(dt) FROM train), min(dt), max(dt) FROM eval
        """).fetchall()[0]
        if not train_end < eval_start:
            raise ValueError("训练与评估日期重叠")
        frame = features.samples(db, event_percent, include_eval=True)
    train = frame[frame.dt < eval_start.isoformat()]
    test = frame[frame.dt >= eval_start.isoformat()].copy()
    selected = {name: cv["selected"] for name, cv in settings["feature_cv"].items()}
    numeric = settings["numeric_features"]
    scores = {"last_week":"week_rate", "four_weeks":"four_week_rate"}
    for name, fit in [("logistic", models.fit_logistic), ("forest", models.fit_forest)]:
        if numeric[name] != features.FEATURE_SETS[selected[name]]:
            raise ValueError("特征清单已变更，请重新运行 06compare_category_alerts.py")
        spec = features.schema(train, numeric[name])
        clf = fit(features.design(train, spec), train.event)
        scores[name] = name + "_probability"
        test[scores[name]] = clf.predict_proba(features.design(test, spec))[:, 1]
        if not np.isfinite(test[scores[name]]).all():
            raise ValueError("模型评分无效")
        if name == choice:
            chosen_model, chosen_spec = clf, spec
    common = test.dropna(subset=features.HISTORY)
    if common.empty:
        raise ValueError("缺少可比样本或模型评分无效")
    report = {
        "selected_method":choice, "feature_sets":selected, "numeric_features":numeric,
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

    stem = folder / "final_eval_20pct"
    if choice in ("logistic", "forest"):
        joblib.dump({"model":chosen_model, "method":choice, "schema":chosen_spec, "threshold":thresholds[choice],
                     "event_percent":event_percent, "train_end":train_end.isoformat(),
                     "sklearn_version":sklearn.__version__}, stem.with_suffix(".joblib"), compress=3)
    test["selected_probability"] = test[scores[choice]]
    test["alert_selected"] = test[f"alert_{choice}"]
    # 仅用 16:00 可知的信息列出所有触发预警的品类。实际缺货结果只用于回放评估。
    candidates = test.loc[test.alert_selected, [
        "dt", "city_id", "store_id", "category", "n", "selected_probability"
    ]].copy()
    candidates.columns = ["日期", "城市ID", "门店ID", "一级品类ID", "15至16时有货SKU数", "16至18时缺货事件风险分数"]
    candidates["告警分数线"] = thresholds[choice]
    candidates.to_csv(folder / "replenishment_candidates.csv", index=False, encoding="utf-8-sig")
    report["replenishment_candidates"] = len(candidates)
    audit = test[["dt","store_id","city_id","category","n","y","event","three_day_rate","selected_probability","alert_selected",*scores.values(),
                  *[f"alert_{method}" for method in scores]]]
    with duckdb.connect() as db:
        db.from_df(audit).write_parquet(str(folder / "final_eval_predictions.parquet"))
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
