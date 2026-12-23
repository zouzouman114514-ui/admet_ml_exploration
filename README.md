# Classical ML for ADMET Prediction: Extrapolation Reliability under Random vs Scaffold Splits

经典机器学习预测 ADMET 的**外推可靠性**：比较随机划分与 Murcko 骨架划分下的预测性能、概率校准、适用域（applicability domain）和稳健性。

本仓库是课程项目的分析代码与最终结果；**不包含数据集**（见“数据”一节）。

## 主要问题

在随机划分上表现好的模型，换到骨架划分（测试集骨架与训练集不重叠）后是否仍然可靠？

- **H1（性能）**：随机划分 vs 骨架划分的主指标差异；
- **H2（校准）**：骨架外推下概率是否变得更不可信；Platt / Isotonic 校准能否修复；
- **H3（适用域）**：按最大 Tanimoto 相似度筛选测试分子，能否降低误差。

## 数据（不随仓库分发）

6 个数据集来自 [Therapeutics Data Commons (TDC)](https://tdcommons.ai/)。请从 TDC 数据集页面或 Harvard Dataverse 下载，并放到 `data/raw/`：

| 仓库内文件名 | TDC 数据集 | TDC 任务类 | 任务 | 清洗后 n |
|---|---|---|---|---:|
| `caco2_wang.csv` | `Caco2_Wang` | ADME | 回归 | 902 |
| `bioavailability_ma.csv` | `Bioavailability_Ma` | ADME | 分类 | 640 |
| `bbb_martins.csv` | `BBB_Martins` | ADME | 分类 | 1965 |
| `clintox.csv` | `ClinTox` | Tox | 分类 | 1440 |
| `ames.csv` | `Ames` | Tox | 分类 | 7255 |
| `cyp3a4_veith.csv` | `CYP3A4_Veith` | ADME | 分类 | 12328 |

清洗后共 24,530 个分子；其中 `bioavailability_ma` 正例率 0.7688、`bbb_martins` 0.7634、`clintox` 0.0646、`ames` 0.5446、`cyp3a4_veith` 0.4145。完整剔除计数见 `results/table1_dataset_summary.csv`。

### 数据获取

可以从 [TDC ADME 页面](https://tdcommons.ai/single_pred_tasks/adme/)、[TDC Tox 页面](https://tdcommons.ai/single_pred_tasks/tox/) 手动下载；也可以安装 `pytdc` 后运行：

```python
from pathlib import Path
from tdc.single_pred import ADME, Tox

raw = Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
for out_name, source, tdc_name in [
    ("caco2_wang", ADME, "Caco2_Wang"),
    ("bioavailability_ma", ADME, "Bioavailability_Ma"),
    ("bbb_martins", ADME, "BBB_Martins"),
    ("clintox", Tox, "ClinTox"),
    ("ames", Tox, "Ames"),
    ("cyp3a4_veith", ADME, "CYP3A4_Veith"),
]:
    source(name=tdc_name).get_data().to_csv(raw / f"{out_name}.csv", index=False)
```

`pytdc` 只用于重新下载数据，不是运行分析脚本的依赖，因此未放入 `requirements.txt`。

> TDC 的代码采用 MIT 许可，但各数据集有各自的许可标注，请以对应数据集页面为准（例如 ADME 页面中 Caco-2 / Bioavailability / BBB 显示 “Not Specified / CC BY 4.0”，CYP3A4 显示 CC BY 4.0）。使用或再分发数据前请核对并引用 TDC 及原数据集论文。若需公开再分发数据，请自行确认条款；本仓库选择不分发数据。

## 环境与依赖

- Python 3.11.18（Windows 上测试）
- 依赖版本见 [`requirements.txt`](requirements.txt)

```powershell
python -m pip install -r requirements.txt
```

分析在 CPU 上运行，不需要 GPU。`05_train.py` 在常规 8 核机器上约 2–4 分钟，全流程约十几分钟。

## 仓库结构

```text
.
├─ src/                 # 01–13 全部分析脚本
├─ results/             # 最终表、指标与预测（不含 pred_cache）
├─ figures/             # Fig 1–4 与补充图 S1–S15（pdf + png）
├─ data/                # 需自行下载；被 .gitignore 忽略
├─ freeze/              # 本地复现记录/快照；被 .gitignore 忽略
├─ requirements.txt
├─ README.md
└─ .gitignore
```

## 运行流程

从项目根目录依次执行：

```powershell
python src/01_clean.py                  # 清洗 TDC 原始 CSV，生成 table1 与 processed 数据
python src/02_feature.py                # Morgan 2048 + MACCS 167 = 2215 维特征
python src/03_splits.py                 # 随机 / 骨架划分，80/10/10；种子 0/1/2
python src/04_qc.py                      # 数据与划分质检
python src/05_train.py                  # 5 模型 × 2 划分 × 3 种子（180 组合）
python src/06_calibration.py            # Raw / Platt / Isotonic + ECE/Brier
python src/07_applicability.py          # Morgan 最大 Tanimoto、分箱、风险-覆盖
python src/08_stats.py                  # H1/H2/H3 的配对 Wilcoxon
python src/09_figures.py                # Fig 1–4
python src/10_robustness.py             # D4：种子波动、指标/覆盖率敏感性
python src/11_fingerprint_sensitivity.py # D4：Morgan / MACCS / Combined 指纹敏感性
python src/12_error_analysis.py          # D4：高误差与高置信度错分样本
python src/13_supplementary_figures.py  # 一次性生成全部补充图 S1–S15（主指标绝对值、可靠性曲线、适用域、种子波动、指纹敏感性、错误分析）
```

> 划分比例实际为 **80/10/10**（`03_splits.py` 的 `FRACS = (0.8, 0.1, 0.1)`）。

## 方法摘要

- **数据**：6 个 ADMET 数据集，清洗后 24,530 个分子；回归 1 个（Caco2），分类 5 个。
- **特征**：Morgan 指纹（2048 位）+ MACCS keys（167 位），拼成 2215 维；不用深度学习。
- **划分**：随机划分（分类分层）与 Murcko 骨架划分；80/10/10；种子 0/1/2。
- **模型**：
  - 回归：Ridge、RandomForest、ExtraTrees、XGBoost、kNN（Jaccard）；
  - 分类：LogisticRegression、RandomForest、ExtraTrees、XGBoost、kNN（Jaccard）。
  - 不做超参数搜索；不包含深度学习模型。
- **评估**：
  - 分类：ROC-AUC、PR-AUC、Brier、ECE；
  - 回归：R²、RMSE、MAE、Spearman。
- **校准**：Raw / Platt（logit 上的 Logistic） / Isotonic；在验证集拟合、测试集评估；ECE 用 10 个等宽 bins。
- **适用域**：测试分子到训练集的最大 Tanimoto 相似度；bin（<0.3、0.3–0.5、0.5–0.7、>0.7）；风险-覆盖曲线（10%–100%）；70% 覆盖率处比较 AD 筛选与随机丢弃（随机对照 20 次重复）。
- **统计**：配对 Wilcoxon 双侧检验、中位数差值、10,000 次 bootstrap 95% CI；H1/H2/H3 的主检验与探索性检验分开。
- **稳健性（D4）**：3 个种子的 gap/pooled SD；PR-AUC / MAE / Spearman 的指标敏感性；50/70/90% 覆盖率敏感性；AD 相似度换指纹；Caco2 高误差与分类高置信度错分检查。

## 主要结果

### H1：随机划分 vs 骨架划分（主性能）

- 分类 75 对（5 数据集 × 5 模型 × 3 种子）：ΔROC-AUC 中位数 **+0.0371**（95% CI 0.0305–0.0477），p<0.001；
- 回归 15 对（5 模型 × 3 种子）：ΔR² 中位数 **+0.1295**（0.0643–0.1427），p=0.0003；
- 例外：`bioavailability_ma`（p=0.4212）与 `clintox`（p=0.3028）的分数据集检验不显著。

### H2：概率校准

- 全部 150 个分类组合均值：ECE Raw 0.0720 → Platt 0.0565 → Isotonic 0.0538；Brier Raw 0.1223 → Platt 0.1212 → Isotonic 0.1228；
- 骨架划分下原始概率的校准显著更差：ECE 中位差 −0.0129、Brier −0.0193（p<0.001）；
- 两种校准都降低 ECE；Platt 还小幅改善 Brier（+0.0010，p=0.023）；Isotonic 对 Brier 无显著改善（p=0.70），且 Brier 高于 Platt（p=0.0004）。

### H3：适用域

- 70% 覆盖率处 AD 筛选优于随机丢弃：分类 Brier 中位差 −0.0130、error_rate −0.0170、回归 RMSE −0.0400（均 p<0.001）；
- 高相似度箱（>0.7）比低相似度箱（<0.3）误差更低：Brier −0.0558、RMSE −0.1255（均 p<0.001）；
- 例外：`bioavailability_ma` 的 AD 在 70% 覆盖率略差于随机丢弃；相似度与误差并非严格单调。

### 稳健性（D4）

- 30 个 dataset × model 中 21 个 gap/SD ratio>1、19 个为 3/3 同向；Bioavailability、ClinTox 的种子波动较弱；
- 指标敏感性：PR-AUC +0.0436、MAE −0.0831、Spearman +0.0873（均 p<0.001）；
- 覆盖率 50/70/90% 下 AD 都显著，但效应随覆盖率升高而减小；
- 指纹敏感性：Morgan 与 Combined 的 max_sim 平均 Spearman 0.939，结论相近；MACCS 较弱，个别数据集/划分甚至差于随机；Bioavailability 对指纹最敏感；
- 高误差/高置信度错分：多数数据集错分样本的平均 max_sim 低于全体（Bioavailability 例外）；存在 max_sim=1.0 的错分样本，提示标签噪声、指纹碰撞或活性悬崖。

## 主要输出

| 内容 | 文件 |
|---|---|
| Table 1 数据摘要 | `results/table1_dataset_summary.csv` |
| Table 2 主性能矩阵（均值 ± SD） | `results/table2_main_results.csv` |
| Table 3 随机 vs 骨架检验 | `results/table3_split_tests.csv` |
| Table 4 校准结果 | `results/table4_calibration.csv` |
| Table 5 适用域分箱与风险-覆盖 | `results/table5_applicability_domain.csv` |
| H1/H2/H3 全部检验 | `results/stat_tests.csv` |
| D4 稳健性 | `results/seed_variability.csv`、`stat_tests_sensitivity.csv`、`tableS_*.csv`、`ad_similarity_correlation.csv`、`error_summary.csv`、`error_examples*.csv` |
| 预测与缓存 | `results/predictions.parquet`、`pred_cache/`（缓存不纳入版本控制） |
| 图 | `figures/fig1_performance_drop.{pdf,png}`、`fig2_reliability`、`fig3_risk_coverage`、`fig4_error_vs_similarity`；补充图分块 `figS1–figS15_*`；论文用合并补充图 `figS1_performance`、`figS2_reliability`、`figS3_applicability`、`figS4_robustness_error` |
| 全模型可靠性结果 | `results/reliability_all_pooled_metrics.csv`（150 行 pooled ECE/Brier）、`results/reliability_all_pooled_curves.csv`（1,313 行曲线点） |

结果文件是完整的；所有指标和检验都能在本地由 `src/01–13` 重新生成。

## 复现性说明

在本地 D5 的复现检查中：

- 36 个 split JSON 的 SHA-256 完全一致；
- RandomForest / ExtraTrees / XGBoost / kNN 的预测与主结果完全一致；
- **LogisticRegression（lbfgs）** 重跑时有轻微数值差异：预测最大绝对差 0.038593，指标最大差 8.44×10⁻⁴（ECE）；下游 calibration/risk-coverage/统计量有相应微小变化；
- 32 个主要/敏感性统计检验中，p<0.05 的显著性判断改变数为 0；H1/H3 的结论和 D4 的种子计数不变。

因此本项目在论文中如实写作：非 logistic 模型精确复现；logistic 存在数值非确定性，但不影响结论。完整的本地检查记录在 `freeze/repro_check.csv`（`freeze/` 不进 Git）。

## 限制

- 只有 3 个随机种子；没有做特征消融（Morgan-only vs MACCS-only vs combined）；
- 只用了二维指纹（Morgan/MACCS），无 3D 构象、靶点信息；
- 适用域只基于 Morgan 最大 Tanimoto，无法覆盖活性悬崖等化学特异性现象；
- 部分数据集样本少、标签有噪声；
- D4 的异常点分析是描述性的（Caco2 top 1% 每组合仅 1 个样本）；
- 不做超参数搜索，模型性能不代表算法上限。

## 引用

- TDC: Huang et al. *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development* (NeurIPS 2021 Datasets and Benchmarks). arXiv:2102.09548.
- 各数据集的原始论文与许可见 TDC 的 [ADME](https://tdcommons.ai/single_pred_tasks/adme/) / [Tox](https://tdcommons.ai/single_pred_tasks/tox/) 页面。
- TDC 代码仓库：<https://github.com/mims-harvard/TDC>。

本仓库不包含第三方数据；数据使用与再分发请遵循 TDC 各数据集页面上的许可条款。
