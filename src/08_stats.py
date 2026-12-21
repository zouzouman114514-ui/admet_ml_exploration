"""D3 步骤 3：配对 Wilcoxon 检验（H1 / H2 / H3）与 Table 3、Table 5。

输入：
    results/metrics.csv
    results/calibration_metrics.csv
    results/ad_bins.csv
    results/risk_coverage.csv

输出：
    results/stat_tests.csv                  所有检验
    results/table3_split_tests.csv          H1：随机 vs 骨架
    results/table5_applicability_domain.csv 适用域分箱 + 70% 覆盖率
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}
CLASSIFICATION_DATASETS = [d for d, t in DATASETS.items() if t == "classification"]
N_BOOT = 10000
BOOT_SEED = 20261219


def paired_test(diffs, rng, n_boot: int = N_BOOT) -> dict:
    """配对差值 → Wilcoxon 统计量、p 值、中位数、bootstrap 95% CI。"""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    result = {
        "n_pairs": n,
        "n_zero": int(np.sum(d == 0)) if n else 0,
        "mean_diff": np.nan,
        "median_diff": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "statistic": np.nan,
        "p_value": np.nan,
    }
    if n == 0:
        return result

    result["mean_diff"] = float(np.mean(d))
    result["median_diff"] = float(np.median(d))

    # Wilcoxon 符号秩检验（双尾；默认去掉零差值）
    try:
        w = wilcoxon(d, alternative="two-sided")
        result["statistic"] = float(w.statistic)
        result["p_value"] = float(w.pvalue)
    except ValueError:
        pass

    # 中位数差值的 bootstrap 95% CI
    idx = rng.integers(0, n, size=(n_boot, n))
    medians = np.median(d[idx], axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    result["ci_low"] = float(lo)
    result["ci_high"] = float(hi)
    return result


def main() -> None:
    metrics = pd.read_csv(RES / "metrics.csv")
    cal = pd.read_csv(RES / "calibration_metrics.csv")
    bins = pd.read_csv(RES / "ad_bins.csv")
    risk = pd.read_csv(RES / "risk_coverage.csv")

    rng = np.random.default_rng(BOOT_SEED)
    rows = []

    def add(family, task, scope, comparison, metric, diffs, note=""):
        r = paired_test(diffs, rng)
        r.update({
            "family": family,
            "task": task,
            "scope": scope,
            "comparison": comparison,
            "metric": metric,
            "note": note,
        })
        rows.append(r)

    def scheme_diff(df, metric, datasets):
        sub = df[(df["metric"] == metric) & (df["dataset"].isin(datasets))]
        piv = sub.pivot_table(
            index=["dataset", "seed", "model"], columns="scheme", values="value"
        ).dropna(subset=["random", "scaffold"])
        return (piv["random"] - piv["scaffold"]).to_numpy()

    # ---------------------------------------------------------------- H1：随机 vs 骨架
    # 分类：每个 数据集 × 模型 × 种子 一对，共 75 对
    add("H1", "classification", "ALL", "random - scaffold", "ROC_AUC",
        scheme_diff(metrics, "ROC_AUC", CLASSIFICATION_DATASETS),
        "5 datasets × 5 models × 3 seeds")

    # 分类分数据集（每个 15 对，探索性）
    for ds in CLASSIFICATION_DATASETS:
        add("H1", "classification", ds, "random - scaffold", "ROC_AUC",
            scheme_diff(metrics, "ROC_AUC", [ds]), "5 models × 3 seeds; exploratory")

    # 回归：每个 模型 × 种子 一对，共 15 对（只有一个回归数据集）
    add("H1", "regression", "ALL", "random - scaffold", "R2",
        scheme_diff(metrics, "R2", ["caco2_wang"]), "5 models × 3 seeds")

    # ---------------------------------------------------------------- H2：校准
    # H2a：原始概率的 random vs scaffold（ECE 与 Brier）
    for metric in ["ECE", "Brier"]:
        add("H2", "classification", "ALL", "random - scaffold", metric,
            scheme_diff(metrics, metric, CLASSIFICATION_DATASETS),
            "raw probabilities; 5 datasets × 5 models × 3 seeds")

    # H2b：同一组合内，Raw / Platt / Isotonic 两两比较（150 组合）
    def method_diff(metric, a, b):
        piv = cal.pivot_table(
            index=["dataset", "scheme", "seed", "model"], columns="method", values=metric
        ).dropna(subset=[a, b])
        return (piv[a] - piv[b]).to_numpy()

    for metric in ["ECE", "Brier"]:
        for a, b in [("raw", "platt"), ("raw", "isotonic"), ("platt", "isotonic")]:
            add("H2", "classification", "ALL", f"{a} - {b}", metric,
                method_diff(metric, a, b),
                "positive = first method higher; 5 datasets × 2 schemes × 5 models × 3 seeds")

    # ---------------------------------------------------------------- H3：适用域
    def h3_diff(metric, coverage=0.7):
        sub = risk[(risk["metric"] == metric) & (risk["coverage"] == coverage)]
        piv = sub.pivot_table(
            index=["dataset", "scheme", "seed", "model"], columns="strategy", values="value"
        ).dropna(subset=["ad", "random"])
        return (piv["ad"] - piv["random"]).to_numpy()

    # 70% 覆盖率：AD vs 随机丢弃
    for metric in ["Brier", "error_rate"]:
        add("H3", "classification", "ALL", "ad - random @70%", metric,
            h3_diff(metric), "negative = AD lower error; 150 pairs")
    add("H3", "regression", "ALL", "ad - random @70%", "RMSE",
        h3_diff("RMSE"), "negative = AD lower error; 30 pairs")

    # 高相似度箱 vs 低相似度箱（探索性）
    def bin_diff(metric):
        sub = bins[bins["metric"] == metric]
        piv = sub.pivot_table(
            index=["dataset", "scheme", "seed", "model"], columns="bin", values="value"
        )
        if ">0.7" not in piv.columns or "<0.3" not in piv.columns:
            return np.array([])
        return (piv[">0.7"] - piv["<0.3"]).dropna().to_numpy()

    add("H3", "classification", "ALL", "bin >0.7 - bin <0.3", "Brier",
        bin_diff("Brier"), "negative = high-sim bin lower error; exploratory")
    add("H3", "regression", "ALL", "bin >0.7 - bin <0.3", "RMSE",
        bin_diff("RMSE"), "negative = high-sim bin lower error; exploratory")

    st = pd.DataFrame(rows)
    cols = [
        "family", "task", "scope", "comparison", "metric",
        "n_pairs", "n_zero", "mean_diff", "median_diff",
        "ci_low", "ci_high", "statistic", "p_value", "note",
    ]
    st = st[cols].sort_values(
        ["family", "task", "scope", "comparison", "metric"]
    ).reset_index(drop=True)
    st.to_csv(RES / "stat_tests.csv", index=False)

    # ---------------------------------------------------------------- Table 3
    t3 = st[(st["family"] == "H1") & ((st["scope"] == "ALL") | (st["task"] == "classification"))].copy()
    t3 = t3[["task", "scope", "metric", "n_pairs", "n_zero", "mean_diff",
             "median_diff", "ci_low", "ci_high", "statistic", "p_value"]]
    t3 = t3.rename(columns={"scope": "dataset"})
    t3.to_csv(RES / "table3_split_tests.csv", index=False)

    # ---------------------------------------------------------------- Table 5
    b = (bins.groupby(["dataset", "scheme", "metric", "bin"], as_index=False)
         .agg(n_combos=("value", "size"),
              n=("n", "mean"),
              mean_sim=("mean_sim", "mean"),
              error=("value", "mean")))
    b["section"] = "bins"
    b["strategy"] = ""

    r = (risk[risk["coverage"] == 0.7]
         .groupby(["dataset", "scheme", "metric", "strategy"], as_index=False)
         .agg(n_combos=("value", "size"),
              n=("n_kept", "mean"),
              error=("value", "mean")))
    r["section"] = "coverage70"
    r["bin"] = ""
    r["mean_sim"] = np.nan

    t5 = pd.concat([b, r], ignore_index=True)
    t5 = t5[["section", "dataset", "scheme", "metric", "bin", "strategy",
             "n_combos", "n", "mean_sim", "error"]]
    t5 = t5.sort_values(
        ["section", "dataset", "scheme", "metric", "bin", "strategy"]
    ).reset_index(drop=True)
    t5.to_csv(RES / "table5_applicability_domain.csv", index=False)

    # ---------------------------------------------------------------- 终端摘要
    main = st[st["scope"] == "ALL"].copy()
    print("主要检验（scope=ALL）：")
    print(main[["family", "task", "comparison", "metric", "n_pairs",
                "median_diff", "p_value"]].round(4).to_string(index=False))
    print(f"\nstat_tests.csv：{len(st)} 行")
    print(f"table3_split_tests.csv：{len(t3)} 行")
    print(f"table5_applicability_domain.csv：{len(t5)} 行")


if __name__ == "__main__":
    main()
