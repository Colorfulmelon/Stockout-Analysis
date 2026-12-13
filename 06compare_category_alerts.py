"""为 16:00 补货决策选择缺货预警模型。达到召回要求后优先减少误报。"""

import warnings
import json

from importlib import import_module

import duckdb
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit

OUTPUT = import_module("03clean_data").OUTPUT
features = import_module("05feature_engineering")


def fit_logistic(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return LogisticRegression(max_iter=300).fit(x, y)


def fit_forest(x, y):
    return RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=30,
                                  max_samples=.65, n_jobs=4, random_state=42).fit(x, y)


def evaluate(y, score, cutoff):
    tn, fp, fn, tp = confusion_matrix(y, score >= cutoff, labels=[False, True]).ravel().tolist()
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None, FPR=fp/(fp+tn) if fp+tn else None)


def recall_cutoff(y, scores, min_tp):
    """取能覆盖至少 min_tp 个真实事件的最高分数线，并列分数一起告警。"""
    positive = np.asarray(scores)[np.asarray(y, dtype=bool)]
    if not 0 < min_tp <= len(positive):
        raise ValueError("无法用上周规则设定有效召回下限")
    return float(np.partition(positive, -min_tp)[-min_tp])


def select_features(train, fit_model, event_percent):
    # 按完整日期切分，每折用之前所有普通日训练，验证接下来 5 个普通日。
    dates = train.dt.drop_duplicates().sort_values().reset_index(drop=True)
    folds = []
    for past, future in TimeSeriesSplit(n_splits=4, test_size=5).split(dates):
        fit = train[train.dt.isin(dates.iloc[past])]
        # 只有存在上周记录时才能与历史规则公平比较。训练仍使用所有合格样本。
        valid = train[train.dt.isin(dates.iloc[future]) & train.week_rate.notna()]
        assert fit.dt.max() < valid.dt.min()
        baseline = evaluate(valid.event, valid.week_rate, event_percent/100)
        scores, metrics = {}, {}
        for name, numeric in features.FEATURE_SETS.items():
            spec = features.schema(fit, numeric)
            model = fit_model(features.design(fit, spec), fit.event)
            prob = model.predict_proba(features.design(valid, spec))[:, 1]
            scores[name] = float(average_precision_score(valid.event, prob))
            # 在验证折的精确率-召回率曲线上比较误报，分数线不用于后续预测。
            cutoff = recall_cutoff(valid.event, prob, baseline["TP"])
            metrics[name] = evaluate(valid.event, prob, cutoff)
            assert metrics[name]["TP"] >= baseline["TP"]
        folds.append({"train_end": str(fit.dt.max().date()), "train_rows": len(fit),
                      "valid_dates": list(dates.iloc[future].dt.strftime("%Y-%m-%d")),
                      "valid_rows": len(valid), "ap": scores, "baseline": baseline,
                      "at_recall_floor": metrics})
        print("Fold", len(folds), {k:v["FP"] for k,v in metrics.items()}, flush=True)
    means = {k: float(np.mean([f["ap"][k] for f in folds])) for k in features.FEATURE_SETS}
    fp = {k: sum(f["at_recall_floor"][k]["FP"] for f in folds) for k in features.FEATURE_SETS}
    return {"folds": folds, "mean_ap": means, "total_fp": fp,
            "selected": min(fp, key=lambda k: (fp[k], -means[k]))}


def main():
    pct = 20
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        frame = features.samples(db, pct)
    train = frame[frame.dt < features.VALID_FROM]
    later = frame[frame.dt >= features.VALID_FROM]
    # 规则与模型在同一批有周历史的记录上比较；不需要固定每店告警数。
    common = later[later.week_rate.notna()]
    cal = common[common.dt < "2024-06-15"]
    check = common[common.dt >= "2024-06-15"]
    cv, numeric, specs, classifiers = {}, {}, {}, {}
    scores = {"last_week": (cal.week_rate, check.week_rate),
              "four_weeks": (cal.four_week_rate, check.four_week_rate)}
    for name, fit_model in [("logistic", fit_logistic), ("forest", fit_forest)]:
        print(name, flush=True)
        cv[name] = select_features(train, fit_model, pct)
        numeric[name] = features.FEATURE_SETS[cv[name]["selected"]]
        spec = features.schema(train, numeric[name])
        specs[name] = spec
        clf = fit_model(features.design(train, spec), train.event)
        classifiers[name] = clf
        scores[name] = (clf.predict_proba(features.design(cal, spec))[:, 1],
                        clf.predict_proba(features.design(check, spec))[:, 1])

    # 校准召回底线来自“上周达到事件门槛，本周就告警”这条直接规则。
    reference = evaluate(cal.event, cal.week_rate, pct/100)
    min_tp = reference["TP"]
    if not min_tp:
        raise ValueError("校准段基线没有命中，无法据此设置有意义的召回下限")
    thresholds, results = {}, {}
    for name, (s_cal, s_check) in scores.items():
        # 刚好能检出至少 min_tp 个正例的最高阈值，并列分数一起告警。
        cutoff = pct/100 if name == "last_week" else recall_cutoff(cal.event, s_cal, min_tp)
        thresholds[name] = cutoff
        results[name] = {"calibration": evaluate(cal.event, s_cal, cutoff),
                         "replay": evaluate(check.event, s_check, cutoff)}
        assert results[name]["calibration"]["TP"] >= min_tp
        assert sum(results[name]["replay"][k] for k in ["TP","FP","FN","TN"]) == len(check)
    selected = min(scores, key=lambda k: (results[k]["calibration"]["FP"], -results[k]["calibration"]["TP"]))
    summary = {"feature_cv":cv, "numeric_features":numeric,
               "event_percent":pct, "training_rows":len(train), "calibration_rows":len(cal),
               "replay_rows":len(check), "replay_before_history_filter":int((later.dt >= "2024-06-15").sum()),
               "calibration_dates":[str(cal.dt.min().date()), str(cal.dt.max().date())],
               "replay_dates":[str(check.dt.min().date()), str(check.dt.max().date())],
               "calibration_choice":selected, "thresholds":thresholds, "results":results}
    stem = features.ROOT / "data" / f"category_alerts_{pct}pct"
    joblib.dump({"schemas":specs, "models":classifiers, "settings":summary}, stem.with_suffix(".joblib"), compress=3)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
