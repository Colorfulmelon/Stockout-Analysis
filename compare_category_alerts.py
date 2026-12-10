"""16:00 品类告警回放。依赖 duckdb、numpy、pandas、scikit-learn 和 joblib。"""

import argparse
import json

import duckdb
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from train_category_model import HISTORY, OUTPUT, ROOT, VALID_FROM, design, samples, schema


def evaluate(y, score, cutoff):
    tn, fp, fn, tp = confusion_matrix(y, score >= cutoff, labels=[False, True]).ravel().tolist()
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None, FPR=fp/(fp+tn) if fp+tn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-percent", type=int, default=20,
                        help="实际新缺货 SKU 占比达到此百分比时，品类记为正例")
    pct = parser.parse_args().event_percent
    if not 1 <= pct <= 100:
        parser.error("--event-percent must be 1 to 100")
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        frame = samples(db)
    frame["event"] = frame.y * 100 >= pct * frame.n
    train = frame[frame.dt < VALID_FROM]
    later = frame[frame.dt >= VALID_FROM]
    # 规则与模型在同一批有周历史的记录上比较；不需要固定每店告警数。
    common = later[later.week_rate.notna()]
    cal = common[common.dt < "2024-06-15"]
    check = common[common.dt >= "2024-06-15"]
    spec = schema(train, HISTORY)
    x_train = design(train, spec)
    x_cal, x_check = design(cal, spec), design(check, spec)
    classifiers = {
        "logistic": LogisticRegression(max_iter=300),
        "forest": RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=30,
                                         max_samples=.65, n_jobs=4, random_state=42),
    }
    scores = {"last_week": (cal.week_rate, check.week_rate),
              "four_weeks": (cal.four_week_rate, check.four_week_rate)}
    for name, clf in classifiers.items():
        clf.fit(x_train, train.event)
        scores[name] = clf.predict_proba(x_cal)[:, 1], clf.predict_proba(x_check)[:, 1]

    # 校准召回底线来自“上周达到事件门槛，本周就告警”这条直接规则。
    reference = evaluate(cal.event, cal.week_rate, pct/100)
    min_tp = reference["TP"]
    if not min_tp:
        raise ValueError("校准段基线没有命中，无法据此设置有意义的召回下限")
    thresholds, results = {}, {}
    for name, (s_cal, s_check) in scores.items():
        # 刚好能检出至少 min_tp 个正例的最高阈值，并列分数一起告警。
        positive_scores = np.asarray(s_cal)[cal.event.to_numpy()]
        cutoff = pct/100 if name == "last_week" else float(np.partition(positive_scores, -min_tp)[-min_tp])
        thresholds[name] = cutoff
        results[name] = {"calibration": evaluate(cal.event, s_cal, cutoff),
                         "replay": evaluate(check.event, s_check, cutoff)}
        assert results[name]["calibration"]["TP"] >= min_tp
        assert sum(results[name]["replay"][k] for k in ["TP","FP","FN","TN"]) == len(check)
    selected = min(scores, key=lambda k: (results[k]["calibration"]["FP"], -results[k]["calibration"]["TP"]))
    summary = {"event_percent":pct, "training_rows":len(train), "calibration_rows":len(cal),
               "replay_rows":len(check), "replay_before_history_filter":int((later.dt >= "2024-06-15").sum()),
               "calibration_dates":[str(cal.dt.min().date()), str(cal.dt.max().date())],
               "replay_dates":[str(check.dt.min().date()), str(check.dt.max().date())],
               "calibration_choice":selected, "thresholds":thresholds, "results":results}
    stem = ROOT / "data" / f"category_alerts_{pct}pct"
    joblib.dump({"schema":spec, "models":classifiers, "settings":summary}, stem.with_suffix(".joblib"), compress=3)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
