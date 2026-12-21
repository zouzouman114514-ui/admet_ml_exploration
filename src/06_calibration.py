"""D3 步骤 1：概率校准（Platt / Isotonic）。

输入：
    results/predictions.parquet     D2 的验证集/测试集预测
    results/metrics.csv             用于核对 raw 指标是否一致

输出：
    results/calibration_metrics.csv       150 组 × 3 方法 = 450 行
    results/calibrated_predictions.parquet 分类测试集预测（raw/platt/isotonic 三列）
    results/reliability_curves.csv        可靠性曲线的分箱数据
    results/table4_calibration.csv        Table 4：按数据集 × 划分 × 方法的 ECE/Brier 均值

用法：
    python src/06_calibration.py
    python src/06_calibration.py --datasets ames cyp3a4_veith
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

CLASSIFICATION_DATASETS = [
    "bioavailability_ma",
    "bbb_martins",
    "clintox",
    "ames",
    "cyp3a4_veith",
]
METHODS = ["raw", "platt", "isotonic"]
EPS = 1e-6
N_BINS = 10


def clip_prob(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def logit(p):
    p = clip_prob(p)
    return np.log(p / (1.0 - p))


def ece_score(y_true, y_prob, n_bins: int = N_BINS) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def reliability_records(y_true, y_prob, n_bins: int = N_BINS):
    """返回 (bin, n, mean_pred, mean_true) 列表；只保留非空箱。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        out.append((b, int(m.sum()), float(y_prob[m].mean()), float(y_true[m].mean())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="D3 概率校准")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    args = ap.parse_args()

    if "all" in args.datasets:
        datasets = CLASSIFICATION_DATASETS
    else:
        datasets = [d for d in args.datasets if d in CLASSIFICATION_DATASETS]
        if not datasets:
            raise SystemExit(f"没有可用的分类数据集：{args.datasets}")

    preds = pd.read_parquet(RES / "predictions.parquet")
    preds = preds[preds["dataset"].isin(datasets)].copy()

    metric_rows = []
    calib_parts = []
    rel_rows = []

    groups = preds.groupby(["dataset", "scheme", "seed", "model"], sort=True)
    for (dataset, scheme, seed, model), g in groups:
        val = g[g["part"] == "val"].sort_values("idx")
        test = g[g["part"] == "test"].sort_values("idx")
        if val.empty or test.empty:
            print(f"[跳过] {dataset} {scheme} seed{seed} {model}：val/test 缺失")
            continue

        y_val = val["y_true"].to_numpy().astype(int)
        p_val = val["y_pred"].to_numpy(dtype=float)
        y_test = test["y_true"].to_numpy().astype(int)
        p_test = test["y_pred"].to_numpy(dtype=float)

        # Platt：对 logit(p) 做一维 Logistic 回归（C=inf 等价于无正则）
        lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
        lr.fit(logit(p_val).reshape(-1, 1), y_val)
        p_platt = lr.predict_proba(logit(p_test).reshape(-1, 1))[:, 1]

        # Isotonic：单调回归
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_val, y_val)
        p_iso = np.clip(iso.predict(p_test), 0.0, 1.0)

        for method, prob in [("raw", p_test), ("platt", p_platt), ("isotonic", p_iso)]:
            metric_rows.append({
                "dataset": dataset,
                "scheme": scheme,
                "seed": int(seed),
                "model": model,
                "method": method,
                "n_val": len(y_val),
                "n_test": len(y_test),
                "ECE": ece_score(y_test, prob),
                "Brier": float(brier_score_loss(y_test, prob)),
            })
            for b, n, mean_pred, mean_true in reliability_records(y_test, prob):
                rel_rows.append({
                    "dataset": dataset,
                    "scheme": scheme,
                    "seed": int(seed),
                    "model": model,
                    "method": method,
                    "bin": b,
                    "n": n,
                    "mean_pred": mean_pred,
                    "mean_true": mean_true,
                })

        calib_parts.append(pd.DataFrame({
            "dataset": dataset,
            "scheme": scheme,
            "seed": int(seed),
            "model": model,
            "idx": test["idx"].to_numpy(),
            "y_true": y_test,
            "p_raw": p_test,
            "p_platt": p_platt,
            "p_isotonic": p_iso,
        }))

    calib = pd.DataFrame(metric_rows)
    calib.to_csv(RES / "calibration_metrics.csv", index=False)

    calibrated = pd.concat(calib_parts, ignore_index=True)
    calibrated.to_parquet(RES / "calibrated_predictions.parquet", index=False)

    rel = pd.DataFrame(rel_rows)
    rel.to_csv(RES / "reliability_curves.csv", index=False)

    # Table 4：按数据集 × 划分 × 方法，对 5 个模型 × 3 个种子取均值
    t4 = (calib.groupby(["dataset", "scheme", "method"], as_index=False)[["ECE", "Brier"]]
          .mean())
    t4["method"] = pd.Categorical(t4["method"], categories=METHODS, ordered=True)
    t4 = t4.sort_values(["dataset", "scheme", "method"]).reset_index(drop=True)
    t4.to_csv(RES / "table4_calibration.csv", index=False)

    # 核对 raw 指标与 D2 metrics.csv 是否一致
    metrics_path = RES / "metrics.csv"
    if metrics_path.exists():
        m = pd.read_csv(metrics_path)
        m = m[(m["metric"].isin(["ECE", "Brier"])) & (m["dataset"].isin(datasets))]
        ref = (m.pivot_table(index=["dataset", "scheme", "seed", "model"],
                             columns="metric", values="value")
                 .reset_index())
        raw = calib[calib["method"] == "raw"].merge(
            ref, on=["dataset", "scheme", "seed", "model"], suffixes=("", "_d2")
        )
        if len(raw):
            d_ece = float(np.max(np.abs(raw["ECE"] - raw["ECE_d2"])))
            d_brier = float(np.max(np.abs(raw["Brier"] - raw["Brier_d2"])))
            print(f"raw 指标与 metrics.csv 的最大差异：ECE={d_ece:.6f}，Brier={d_brier:.6f}")

    print(f"\n组合数：{len(calib) // len(METHODS)}；校准指标行数：{len(calib)}")
    print(f"校准后预测行数：{len(calibrated):,}；可靠性分箱行数：{len(rel)}")
    print("\n按方法汇总（全部 150 组均值）：")
    print(calib.groupby("method")[["ECE", "Brier"]].mean().reindex(METHODS).round(4))
    print("\nTable 4 已写入 results/table4_calibration.csv")


if __name__ == "__main__":
    main()
