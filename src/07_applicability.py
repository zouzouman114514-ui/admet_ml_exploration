"""D3 步骤 2：适用域（Morgan 最大 Tanimoto + 分箱 + 风险-覆盖 + 随机对照）。

输入：
    results/predictions.parquet           D2 预测（只取 test）
    data/processed/{name}_X.npz           morgan (n, 2048)
    data/splits/{name}_{scheme}_seed{seed}.json

输出：
    results/ad_similarity.parquet         测试集每个分子的 max_sim
    results/ad_bins.csv                   相似度分箱内的误差
    results/risk_coverage.csv             风险-覆盖曲线（AD vs 随机丢弃）

用法：
    python src/07_applicability.py
    python src/07_applicability.py --datasets caco2_wang cyp3a4_veith
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SPL = ROOT / "data" / "splits"
RES = ROOT / "results"

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}
SCHEMES = ["random", "scaffold"]
SEEDS = [0, 1, 2]
MODEL_ORDER = ["linear", "rf", "et", "xgb", "knn"]

BIN_EDGES = [0.0, 0.3, 0.5, 0.7, 1.0001]
BIN_LABELS = ["<0.3", "0.3-0.5", "0.5-0.7", ">0.7"]
COVERAGES = [round(0.1 * i, 1) for i in range(1, 11)]
CHUNK = 512
DEFAULT_REPEATS = 20


def max_tanimoto(X_test: np.ndarray, X_train: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """每个测试分子到训练集所有分子的最大 Tanimoto 相似度。"""
    Xt = csr_matrix(X_test.astype(np.float32))
    Xr = csr_matrix(X_train.astype(np.float32))
    a = np.asarray(Xt.sum(axis=1)).ravel()
    b = np.asarray(Xr.sum(axis=1)).ravel()

    out = np.zeros(Xt.shape[0], dtype=np.float32)
    for start in range(0, Xt.shape[0], chunk):
        stop = min(start + chunk, Xt.shape[0])
        inter = (Xt[start:stop] @ Xr.T).toarray()
        denom = a[start:stop, None] + b[None, :] - inter
        sim = np.where(denom > 0, inter / denom, 0.0)
        out[start:stop] = sim.max(axis=1)
    return out


def eval_metrics(y_true, y_pred, task: str) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred, dtype=float)
    if task == "regression":
        return {"RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
    y_true = y_true.astype(int)
    p = np.clip(y_pred, 0.0, 1.0)
    acc = float(np.mean((p >= 0.5) == y_true))
    return {
        "Brier": float(np.mean((p - y_true) ** 2)),
        "error_rate": float(1.0 - acc),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="D3 适用域分析")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = ap.parse_args()

    if "all" in args.datasets:
        datasets = list(DATASETS)
    else:
        datasets = [d for d in args.datasets if d in DATASETS]
        if not datasets:
            raise SystemExit(f"没有可用数据集：{args.datasets}")

    # ------------------------------------------------------------ 1. 相似度
    sim_rows = []
    for name in datasets:
        X = np.load(PROC / f"{name}_X.npz")["morgan"]
        for scheme in SCHEMES:
            for seed in SEEDS:
                d = json.loads((SPL / f"{name}_{scheme}_seed{seed}.json").read_text(encoding="utf-8"))
                train_idx = np.asarray(d["train"], dtype=int)
                test_idx = np.asarray(d["test"], dtype=int)
                sims = max_tanimoto(X[test_idx], X[train_idx])
                for idx, s in zip(test_idx, sims):
                    sim_rows.append({
                        "dataset": name,
                        "scheme": scheme,
                        "seed": int(seed),
                        "part": "test",
                        "idx": int(idx),
                        "max_sim": float(s),
                    })
        print(f"[相似度] {name}：完成 2 种划分 × 3 个种子")

    sim = pd.DataFrame(sim_rows)
    sim.to_parquet(RES / "ad_similarity.parquet", index=False)
    print(f"ad_similarity.parquet：{len(sim):,} 行")

    # ------------------------------------------------------------ 2. 合并预测
    preds = pd.read_parquet(RES / "predictions.parquet")
    preds = preds[(preds["part"] == "test") & (preds["dataset"].isin(datasets))].copy()
    merged = preds.merge(
        sim, on=["dataset", "scheme", "seed", "part", "idx"], how="left"
    )
    n_missing = int(merged["max_sim"].isna().sum())
    if n_missing:
        print(f"[警告] 有 {n_missing} 条测试预测没有匹配到相似度")
    merged["bin"] = pd.cut(
        merged["max_sim"], bins=BIN_EDGES, labels=BIN_LABELS, right=False, include_lowest=True
    )

    # ------------------------------------------------------------ 3. 分箱
    bin_rows = []
    for (dataset, scheme, seed, model, bin_label), g in merged.groupby(
        ["dataset", "scheme", "seed", "model", "bin"], observed=True, sort=True
    ):
        task = DATASETS[dataset]
        m = eval_metrics(g["y_true"], g["y_pred"], task)
        for metric_name, value in m.items():
            bin_rows.append({
                "dataset": dataset,
                "scheme": scheme,
                "seed": int(seed),
                "model": model,
                "bin": str(bin_label),
                "n": len(g),
                "mean_sim": float(g["max_sim"].mean()),
                "metric": metric_name,
                "value": value,
            })
    bins = pd.DataFrame(bin_rows)
    bins.to_csv(RES / "ad_bins.csv", index=False)
    print(f"ad_bins.csv：{len(bins):,} 行")

    # ------------------------------------------------------------ 4. 风险-覆盖
    risk_rows = []
    ds_pos = {d: i for i, d in enumerate(DATASETS)}
    for (dataset, scheme, seed, model), g in merged.groupby(
        ["dataset", "scheme", "seed", "model"], sort=True
    ):
        task = DATASETS[dataset]
        g = g.sort_values("max_sim", ascending=False)
        y = g["y_true"].to_numpy()
        p = g["y_pred"].to_numpy(dtype=float)
        sims = g["max_sim"].to_numpy(dtype=float)
        n = len(g)

        # 每个组合固定一个随机种子，保证随机对照可复现
        rng = np.random.default_rng(
            100000 * int(seed)
            + 1000 * ds_pos[dataset]
            + 100 * (0 if scheme == "random" else 1)
            + 10 * MODEL_ORDER.index(model)
        )

        for cov in COVERAGES:
            k = max(1, int(round(cov * n)))

            # AD：按相似度从高到低取前 k 个
            idx_ad = np.argsort(-sims)[:k]
            ad_metrics = eval_metrics(y[idx_ad], p[idx_ad], task)

            # 随机丢弃：同样大小，重复 repeats 次取平均
            rand_sum = {m: 0.0 for m in ad_metrics}
            for _ in range(args.repeats):
                idx_r = rng.choice(n, size=k, replace=False)
                mm = eval_metrics(y[idx_r], p[idx_r], task)
                for m in rand_sum:
                    rand_sum[m] += mm[m]

            for metric_name, ad_val in ad_metrics.items():
                risk_rows.append({
                    "dataset": dataset,
                    "scheme": scheme,
                    "seed": int(seed),
                    "model": model,
                    "coverage": cov,
                    "strategy": "ad",
                    "n_kept": k,
                    "metric": metric_name,
                    "value": ad_val,
                })
                risk_rows.append({
                    "dataset": dataset,
                    "scheme": scheme,
                    "seed": int(seed),
                    "model": model,
                    "coverage": cov,
                    "strategy": "random",
                    "n_kept": k,
                    "metric": metric_name,
                    "value": rand_sum[metric_name] / args.repeats,
                })

    risk = pd.DataFrame(risk_rows)
    risk.to_csv(RES / "risk_coverage.csv", index=False)
    print(f"risk_coverage.csv：{len(risk):,} 行")

    # ------------------------------------------------------------ 5. 自检
    full = risk[risk["coverage"] == 1.0]
    piv = full.pivot_table(
        index=["dataset", "scheme", "seed", "model", "metric"],
        columns="strategy", values="value",
    )
    diff_full = float((piv["ad"] - piv["random"]).abs().max()) if len(piv) else 0.0
    print(f"100% 覆盖率时 AD 与 random 的最大差异：{diff_full:.6f}")

    print("\n平均最大相似度（按数据集 × 划分）：")
    print(sim.groupby(["dataset", "scheme"])["max_sim"].mean().round(3).unstack())
    print("\n完成：results/ad_similarity.parquet、ad_bins.csv、risk_coverage.csv")


if __name__ == "__main__":
    main()
