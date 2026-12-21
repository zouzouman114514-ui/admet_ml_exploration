"""D4 步骤 1：种子波动、指标敏感性、覆盖率敏感性。

输入：
    results/metrics.csv             D2 的 180 组合指标
    results/risk_coverage.csv       D3 的风险-覆盖结果

输出：
    results/seed_variability.csv            30 个 dataset × model 的种子波动
    results/stat_tests_sensitivity.csv      12 个敏感性检验
    results/tableS_coverage_sensitivity.csv 50/70/90% 覆盖率汇总

用法：
    python src/10_robustness.py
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
DS_ORDER = ["caco2_wang", "bioavailability_ma", "bbb_martins", "clintox", "ames", "cyp3a4_veith"]
CLASSIFICATION_DATASETS = [d for d in DS_ORDER if DATASETS[d] == "classification"]
MODEL_ORDER = ["linear", "rf", "et", "xgb", "knn"]
N_BOOT = 10000
BOOT_SEED = 20261219


def main_metric(dataset: str) -> str:
    return "R2" if DATASETS[dataset] == "regression" else "ROC_AUC"


def paired_test(values: np.ndarray) -> dict:
    """Wilcoxon、中位数差值、bootstrap 95% CI。"""
    d = np.asarray(values, dtype=float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(BOOT_SEED)
    n = len(d)
    out = {
        "n_pairs": int(n),
        "n_zero": int(np.sum(d == 0)) if n else 0,
        "mean_diff": np.nan,
        "median_diff": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "statistic": np.nan,
        "p_value": np.nan,
    }
    if n == 0:
        return out
    out["mean_diff"] = float(np.mean(d))
    out["median_diff"] = float(np.median(d))
    try:
        w = wilcoxon(d, alternative="two-sided")
        out["statistic"] = float(w.statistic)
        out["p_value"] = float(w.pvalue)
    except ValueError:
        pass
    meds = np.median(d[rng.integers(0, n, size=(N_BOOT, n))], axis=1)
    out["ci_low"], out["ci_high"] = [float(x) for x in np.percentile(meds, [2.5, 97.5])]
    return out


def main() -> None:
    metrics = pd.read_csv(RES / "metrics.csv")
    risk = pd.read_csv(RES / "risk_coverage.csv")

    # ------------------------------------------------------------ 1. 种子波动
    seed_rows = []
    for ds in DS_ORDER:
        metric = main_metric(ds)
        for model in MODEL_ORDER:
            sub = metrics[(metrics["dataset"] == ds) & (metrics["metric"] == metric)
                          & (metrics["model"] == model)]
            piv = sub.pivot_table(index="seed", columns="scheme", values="value").dropna()
            r = piv["random"].to_numpy()
            s = piv["scaffold"].to_numpy()
            gap = float(r.mean() - s.mean())
            sd_r = float(r.std(ddof=1))
            sd_s = float(s.std(ddof=1))
            pooled = float(np.sqrt((sd_r ** 2 + sd_s ** 2) / 2.0))
            seed_rows.append({
                "dataset": ds,
                "task": DATASETS[ds],
                "model": model,
                "metric": metric,
                "n_seeds": len(piv),
                "random_mean": float(r.mean()),
                "random_sd": sd_r,
                "scaffold_mean": float(s.mean()),
                "scaffold_sd": sd_s,
                "gap": gap,
                "pooled_sd": pooled,
                "ratio": gap / pooled if pooled > 0 else np.nan,
                "n_pos_seeds": int(np.sum(r > s)),
            })
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(RES / "seed_variability.csv", index=False)

    # ------------------------------------------------------------ 2. 指标敏感性
    test_rows = []

    def add_test(family, task, comparison, metric, values, note):
        r = paired_test(values)
        r.update({
            "family": family,
            "task": task,
            "scope": "ALL",
            "comparison": comparison,
            "metric": metric,
            "note": note,
        })
        test_rows.append(r)

    def scheme_diff(metric, datasets):
        sub = metrics[(metrics["metric"] == metric) & (metrics["dataset"].isin(datasets))]
        piv = sub.pivot_table(index=["dataset", "seed", "model"], columns="scheme",
                              values="value").dropna(subset=["random", "scaffold"])
        return (piv["random"] - piv["scaffold"]).to_numpy()

    # 分类：PR-AUC（75 对）
    add_test("H1", "classification", "random - scaffold", "PR_AUC",
             scheme_diff("PR_AUC", CLASSIFICATION_DATASETS),
             "sensitivity: classification primary metric replaced by PR-AUC; positive = random better")
    # 回归：MAE、Spearman（各 15 对）
    add_test("H1", "regression", "random - scaffold", "MAE",
             scheme_diff("MAE", ["caco2_wang"]),
             "sensitivity: MAE; negative = random lower error")
    add_test("H1", "regression", "random - scaffold", "Spearman",
             scheme_diff("Spearman", ["caco2_wang"]),
             "sensitivity: Spearman; positive = random better")

    # ------------------------------------------------------------ 3. 覆盖率敏感性
    def coverage_diff(metric, coverage, datasets):
        sub = risk[(risk["metric"] == metric) & (risk["coverage"] == coverage)
                   & (risk["dataset"].isin(datasets))]
        piv = sub.pivot_table(index=["dataset", "scheme", "seed", "model"],
                              columns="strategy", values="value").dropna(subset=["ad", "random"])
        return (piv["ad"] - piv["random"]).to_numpy()

    for cov in [0.5, 0.7, 0.9]:
        add_test("H3", "classification", f"ad - random @{int(cov * 100)}%", "Brier",
                 coverage_diff("Brier", cov, CLASSIFICATION_DATASETS),
                 "sensitivity: coverage; negative = AD lower error")
        add_test("H3", "classification", f"ad - random @{int(cov * 100)}%", "error_rate",
                 coverage_diff("error_rate", cov, CLASSIFICATION_DATASETS),
                 "sensitivity: coverage; negative = AD lower error")
        add_test("H3", "regression", f"ad - random @{int(cov * 100)}%", "RMSE",
                 coverage_diff("RMSE", cov, ["caco2_wang"]),
                 "sensitivity: coverage; negative = AD lower error")

    st = pd.DataFrame(test_rows)
    st = st[["family", "task", "scope", "comparison", "metric", "n_pairs", "n_zero",
             "mean_diff", "median_diff", "ci_low", "ci_high", "statistic", "p_value", "note"]]
    st = st.sort_values(["family", "task", "metric", "comparison"]).reset_index(drop=True)
    st.to_csv(RES / "stat_tests_sensitivity.csv", index=False)

    # Table S：覆盖率敏感性汇总（从 comparison 中解析覆盖率）
    cov_df = st[st["family"] == "H3"].copy()
    cov_df["coverage"] = cov_df["comparison"].str.extract(r"@(\d+)%").astype(float) / 100.0
    cov_table = cov_df[["coverage", "task", "metric", "n_pairs", "median_diff",
                        "ci_low", "ci_high", "statistic", "p_value"]].copy()
    cov_table = cov_table.sort_values(["coverage", "task", "metric"]).reset_index(drop=True)
    cov_table.to_csv(RES / "tableS_coverage_sensitivity.csv", index=False)

    # ------------------------------------------------------------ 终端摘要
    print("种子波动（30 个 dataset × model）：")
    print(f"  ratio > 1：{int((seed_df['ratio'] > 1).sum())} / {len(seed_df)}；"
          f"3/3 符号一致：{int((seed_df['n_pos_seeds'] == 3).sum())} / {len(seed_df)}")
    print("\n指标/覆盖率敏感性检验：")
    show = st[["family", "task", "comparison", "metric", "n_pairs", "median_diff", "p_value"]].copy()
    show["p_value"] = show["p_value"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.4g}")
    print(show.round({"median_diff": 4}).to_string(index=False))
    print(f"\nseed_variability.csv：{len(seed_df)} 行")
    print(f"stat_tests_sensitivity.csv：{len(st)} 行")
    print(f"tableS_coverage_sensitivity.csv：{len(cov_table)} 行")


if __name__ == "__main__":
    main()
