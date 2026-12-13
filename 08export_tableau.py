"""将 DuckDB 清洗结果与最终预测导出为三个 Tableau 数据源。

依赖 duckdb 和 tableauhyperapi。运行 python 08export_tableau.py。
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from tableauhyperapi import Connection, CreateMode, HyperProcess, Telemetry, escape_string_literal

OUTPUT = Path(__file__).resolve().parent / "data" / "cleaned.duckdb"


DEST = OUTPUT.parent / "tableau"
KEYS = '''dt AS "日期", city_id::INTEGER AS "城市编号", store_id::INTEGER AS "门店编号",
          first_category_id::INTEGER AS "一级品类编号", product_id::INTEGER AS "商品编号"'''


def export(db, hyper, stage, name, query, checks):
    parquet = stage / f"{name}.parquet"
    db.sql(query).write_parquet(str(parquet))
    expected = db.read_parquet(str(parquet)).count("*").fetchall()[0][0]
    path = stage / f"{name}.hyper"
    with Connection(hyper.endpoint, str(path), CreateMode.CREATE) as conn:
        conn.execute_command('CREATE SCHEMA "Extract"')
        table = '"Extract"."Extract"'
        conn.execute_command(f"""CREATE TABLE {table} AS SELECT * FROM
            external({escape_string_literal(str(parquet))}, FORMAT => 'parquet')""")
        actual = conn.execute_scalar_query(f"SELECT count(*) FROM {table}")
        if actual != expected:
            raise ValueError(f"{name} 导出行数不一致")
        values = conn.execute_list_query(f"SELECT {checks} FROM {table}")[0]
    print(f"{name}: {actual:,} rows, checks={values}", flush=True)
    return actual, values


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    report = json.loads((OUTPUT.parent / "final_eval_20pct.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=DEST) as tmp, duckdb.connect(str(OUTPUT), read_only=True) as db:
        stage = Path(tmp)
        db.execute("""CREATE TEMP VIEW ordinary AS
            SELECT dt, city_id, store_id, first_category_id, product_id, hours_stock_status AS s
            FROM train JOIN product_categories USING(product_id)
            WHERE holiday_flag=0 AND activity_flag=0 AND discount>0 AND discount<=1""")
        days, out_hours, starts_17, risk_17 = db.sql("""SELECT count(*), sum(list_sum(s[7:22])),
            countif(s[17]=0 AND s[18]=1), countif(s[17]=0) FROM ordinary""").fetchall()[0]
        predictions = db.read_parquet(str(OUTPUT.parent / "final_eval_predictions.parquet"))
        db.execute("CREATE TEMP VIEW predictions AS " + predictions.sql_query())
        with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU,
                          parameters={"log_dir":str(stage)}) as hyper:
            n, hour_checks = export(db, hyper, stage, "01_hourly", f"""
                SELECT {KEYS}, h::INTEGER AS "小时", s[h+1]::INTEGER AS "缺货标记",
                       (h>6 AND s[h]=0)::INTEGER AS "上小时有货数",
                       (h>6 AND s[h]=0 AND s[h+1]=1)::INTEGER AS "新发缺货数"
                FROM ordinary CROSS JOIN range(6,22) hours(h)""",
                '''sum("缺货标记"), sum("新发缺货数"),
                   sum(CASE WHEN "小时"=17 THEN "新发缺货数" ELSE 0 END),
                   sum(CASE WHEN "小时"=17 THEN "上小时有货数" ELSE 0 END)''')
            if n != days*16 or tuple(hour_checks[i] for i in (0,2,3)) != (out_hours,starts_17,risk_17):
                raise ValueError("小时明细与原始数组不一致")
            _, event_checks = export(db, hyper, stage, "02_episodes", f"""
                WITH runs AS (
                    SELECT *, coalesce(list_filter(range(h+1,22), lambda j: s[j+1]=0)[1],22) AS stop_h
                    FROM ordinary CROSS JOIN range(6,22) hours(h)
                    WHERE s[h+1]=1 AND (h=6 OR s[h]=0)
                ) SELECT {KEYS}, h::INTEGER AS "观察开始小时", stop_h::INTEGER AS "观察结束小时",
                    (stop_h-h)::INTEGER AS "观察时长", (h=6) AS "起点未知",
                    (stop_h=22) AS "闭店仍缺货", (h>6 AND stop_h<22) AS "完整事件",
                    1::INTEGER AS "事件数" FROM runs""",
                '''sum("观察时长"), sum(CASE WHEN NOT "起点未知" THEN 1 ELSE 0 END)''')
            if tuple(event_checks) != (out_hours, hour_checks[1]):
                raise ValueError("事件时长或起点与小时明细不一致")
            n, replay = export(db, hyper, stage, "03_alert_replay", """
                SELECT dt::DATE AS "日期", city_id::INTEGER AS "城市编号", store_id::INTEGER AS "门店编号",
                    category::INTEGER AS "一级品类编号", n::INTEGER AS "候选SKU数", y::INTEGER AS "实际新缺货SKU数",
                    event AS "实际品类事件", selected_probability AS "模型事件概率",
                    week_rate AS "上周同期缺货率", four_week_rate AS "四周同期缺货率",
                    alert_selected AS "模型告警", alert_last_week AS "上周规则告警",
                    alert_four_weeks AS "四周规则告警",
                    (week_rate IS NOT NULL AND four_week_rate IS NOT NULL) AS "三方可比"
                FROM predictions""",
                '''sum(CASE WHEN "三方可比" THEN 1 ELSE 0 END),
                   sum(CASE WHEN "三方可比" AND "模型告警" AND NOT "实际品类事件" THEN 1 ELSE 0 END)''')
            if (n, *replay) != (report["eval_rows"], report["common_rows"], report["common_comparison"][report["selected_method"]]["FP"]):
                raise ValueError("预警回放与最终验证报告不一致")
        for path in stage.glob("*.hyper"):
            path.replace(DEST / path.name)
        print(f"17:00 {starts_17:,} / {risk_17:,} = {starts_17/risk_17:.4%}")


if __name__ == "__main__":
    main()
