"""在训练集最后 21 个自然日回放 17 时的上周同期基线；只比较两天都属于普通日的记录。"""

import duckdb

from clean_data import OUTPUT


def weekly_baseline(db):
    # DuckDB 数组第 17 项对应 16:00–17:00。预测时第 18、19 项尚未知。
    return db.execute("""
        WITH ordinary AS (
            SELECT store_id, product_id, dt, hours_stock_status[17] AS prior_hour,
                   greatest(hours_stock_status[18], hours_stock_status[19]) AS window_out
            FROM train WHERE holiday_flag = 0 AND activity_flag = 0 AND discount > 0 AND discount <= 1
        ), replay AS (
            SELECT today.window_out AS outcome, week_ago.window_out AS alert
            FROM ordinary today
            LEFT JOIN ordinary week_ago
              ON week_ago.store_id = today.store_id AND week_ago.product_id = today.product_id
             AND week_ago.dt = today.dt - 7
            WHERE today.dt >= (SELECT max(dt) - 20 FROM train) AND today.prior_hour = 0
        )
        SELECT count(*) AS eligible, count(alert) AS covered,
               countif(alert = 1 AND outcome = 1) AS tp, countif(alert = 1 AND outcome = 0) AS fp,
               countif(alert = 0 AND outcome = 1) AS fn, countif(alert = 0 AND outcome = 0) AS tn
        FROM replay
    """).fetchall()[0]


if __name__ == "__main__":
    with duckdb.connect(str(OUTPUT), read_only=True) as db:
        eligible, covered, tp, fp, fn, tn = weekly_baseline(db)
    if tp + fp + fn + tn != covered:
        raise ValueError("混淆矩阵与可比较样本数不一致")
    print(f"eligible={eligible}, covered={covered}, TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    for name, numerator, denominator in [
        ("Coverage", covered, eligible), ("Precision", tp, tp+fp),
        ("Recall", tp, tp+fn), ("FPR", fp, fp+tn),
    ]:
        print(f"{name}: {numerator/denominator:.2%}" if denominator else f"{name}: N/A")
