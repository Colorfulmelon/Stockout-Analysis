# 生鲜零售缺货预警

门店每天 16:00 要判断哪些品类值得优先核查。本项目使用叮咚买菜公开的 FreshRetailNet-50K 数据，比较历史规则和逻辑回归在新发缺货率高峰期随后两小时内识别品类缺货风险的能力。

在官方评估集的 46,678 条共同样本上，逻辑回归较上周同期规则**少发出 2,984 次误报，代价是多漏掉 137 次事件**。

## 缺货从什么时候开始？

分析覆盖 18 个城市。训练集的 59 个普通日中，17:00–18:00 的总体新发缺货率为 7.28%，是按时段汇总后的最高值。21:00–22:00 的缺货占比达到 40.16%。前一个指标衡量原本有货的商品开始缺货的风险，后一个指标也包含此前已经缺货、一直没有恢复的商品。

![各城市分时新发缺货率热力图](assets/heatmap.png)

## 告警目标与验证结果

每条预测对应一个门店、一个一级品类和一个普通日。若 15:00–16:00 有货的 SKU 中，至少 20% 在 16:00–18:00 转为缺货，则记为一次事件。模型使用城市、品类、星期几，以及同店同品类的上周和过去四周同星期缺货率。

|方法|正确告警|误报|漏报|正确静默|告警命中率|召回率|
|-|-:|-:|-:|-:|-:|-:|
|上周同期|2,894|7,070|5,696|31,018|29.04%|33.69%|
|四周同期|3,203|8,056|5,387|30,032|28.45%|37.29%|
|逻辑回归|2,757|4,086|5,833|34,002|40.29%|32.10%|

![逻辑回归告警混淆矩阵](<assets/confusion matrix.png>)

先按时间比较逻辑回归、随机森林与历史规则，再用全部 603,863 条合格训练样本重训逻辑回归，沿用训练阶段选定的告警阈值。官方评估期覆盖 2024 年 6 月 26 日至 7 月 2 日，筛选后有 5 个普通日。表中三种方法采用相同样本。实际减少的缺货或损耗还需要门店干预数据来验证。[完整评估结果](data/final_logistic_20pct.json)



## 复现

在项目根目录运行以下命令。项目使用 Python 3.12，原始文件由下载脚本校验 SHA-256。

```bash
python -m pip install duckdb numpy pandas scikit-learn joblib tableauhyperapi
python download_data.py
python clean_data.py
python analyze_stockout_peaks.py
python analyze_category_profiles.py
python compare_category_alerts.py
python final_logistic_eval.py
python export_tableau.py
```

清洗流程检查缺失、重复、取值范围以及小时与日汇总的一致性，剔除discount等于 0 或大于 1 的记录。Tableau 导出写入 `data/tableau/`，包含小时观测、连续缺货事件和模型预警回放三张 Hyper 表，可分别用于城市热力图、缺货持续时间分析和告警明细核查。

## 数据来源

数据由 Dingdong-Inc 发布，许可为 CC BY 4.0。城市、门店、商品和品类使用数据集中的公开编码。[FreshRetailNet-50K 数据卡](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)

