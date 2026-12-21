"""D4 步骤 2：AD 相似度的指纹敏感性（Morgan / MACCS / Combined）。

输入：
    results/predictions.parquet           D2 测试集预测（raw 概率）
    results/risk_coverage.csv             D3 的 70% 随机丢弃基线
    results/ad_similarity.parquet         D3 的 Morgan 相似度（用于一致性核对）
    data/processed/{name}_X.npz           morgan / maccs
    data/splits/{name}_{scheme}_seed{seed}.json

输出：
    results/ad_similarity_fp.parquet              三种指纹的最大 Tanimoto 相似度
    results/ad_fingerprint_sensitivity.csv        70% 覆盖率下每个组合的 AD 误差
    results/tableS_fingerprint_sensitivity.csv    按数据集 × 划分 × 指纹汇总
    results/ad_similarity_correlation.csv         三种指纹 max_sim 的 Spearman 相关

用法：
    python src/11_fingerprint_sensitivity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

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
FPS = ["Morgan", "MACCS", "Combined"]
CHUNK = 512
COVERAGE = 0.7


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


def main() -> None:
    # ------------------------------------------------------------ 1. 三种指纹的相似度
    sim_rows = []
    for name in DATASETS:
        z = np.load(PROC / f"{name}_X.npz")
        fp_matrices = {
            "Morgan": z["morgan"],
            "MACCS": z["maccs"],
            "Combined": np.hstack([z["morgan"], z["maccs"]]),
        }

        for scheme in SCHEMES:
            for seed in SEEDS:
                d = json.loads((SPL / f"{name}_{scheme}_seed{seed}.json").read_text(encoding="utf-8"))
                train_idx = np.asarray(d["train"], dtype=int)
                test_idx = np.asarray(d["test"], dtype=int)

                for fp_name, X in fp_matrices.items():
                    sims = max_tanimoto(X[test_idx], X[train_idx])
                    for idx, s in zip(test_idx, sims):
                        sim_rows.append({
                            "dataset": name,
                            "scheme": scheme,
                            "seed": int(seed),
                            "part": "test",
                            "fp": fp_name,
                            "idx": int(idx),
                            "max_sim": float(s),
                        })

        print(f"[相似度] {name}：3 种指纹 × 2 种划分 × 3 个种子")

    sim = pd.DataFrame(sim_rows)
    sim.to_parquet(RES / "ad_similarity_fp.parquet", index=False)
    print(f"\nad_similarity_fp.parquet：{len(sim):,} 行")

    # Morgan 与 D3 现有结果的一致性
    d3_path = RES / "ad_similarity.parquet"
    if d3_path.exists():
        d3 = pd.read_parquet(d3_path)
        chk = sim[sim["fp"] == "Morgan"].merge(
            d3, on=["dataset", "scheme", "seed", "part", "idx"],
            suffixes=("", "_d3"),
        )
        diff = float(np.max(np.abs(chk["max_sim"] - chk["max_sim_d3"])))
        print(f"Morgan 与 D3 ad_similarity.parquet 的最大差异：{diff:.2e}")

    # ------------------------------------------------------------ 2. 70% 覆盖率下的 AD 误差
    preds = pd.read_parquet(RES / "predictions.parquet")
    preds = preds[preds["part"] == "test"].copy()

    sens_rows = []
    for fp_name in FPS:
        s = sim[sim["fp"] == fp_name][["dataset", "scheme", "seed", "idx", "max_sim"]]
        merged = preds.merge(s, on=["dataset", "scheme", "seed", "idx"], how="left")
        n_missing = int(merged["max_sim"].isna().sum())
        if n_missing:
            print(f"[警告] {fp_name}：有 {n_missing} 条测试预测缺少相似度")

        for (dataset, scheme, seed, model), g in merged.groupby(
            ["dataset", "scheme", "seed", "model"], sort=True
        ):
            g = g.sort_values("max_sim", ascending=False)
            n = len(g)
            k = max(1, int(round(COVERAGE * n)))
            # 与 07_applicability.py 保持一致：在已按 max_sim 降序的组内
            # 用 np.argsort(-sims)[:k]，并列值的选取与 D3 完全相同。
            sims = g["max_sim"].to_numpy(dtype=float)
            top = g.iloc[np.argsort(-sims)[:k]]
            y = top["y_true"].to_numpy()
            p = top["y_pred"].to_numpy(dtype=float)
            if DATASETS[dataset] == "classification":
                p = np.clip(p, 0.0, 1.0)

            if DATASETS[dataset] == "classification":
                metric = "Brier"
                value = float(np.mean((p - y.astype(int)) ** 2))
            else:
                metric = "RMSE"
                value = float(np.sqrt(np.mean((p - y.astype(float)) ** 2)))

            sens_rows.append({
                "dataset": dataset,
                "scheme": scheme,
                "seed": int(seed),
                "model": model,
                "fp": fp_name,
                "coverage": COVERAGE,
                "metric": metric,
                "n_kept": k,
                "value": value,
            })

    sens = pd.DataFrame(sens_rows)
    sens.to_csv(RES / "ad_fingerprint_sensitivity.csv", index=False)
    print(f"ad_fingerprint_sensitivity.csv：{len(sens):,} 行")

    risk = pd.read_csv(RES / "risk_coverage.csv")

    # Morgan 与 D3 risk_coverage 在 70% 覆盖率处的一致性
    ref = risk[(risk["coverage"] == COVERAGE) & (risk["strategy"] == "ad")][
        ["dataset", "scheme", "seed", "model", "metric", "value"]
    ].rename(columns={"value": "value_ref"})
    chk2 = sens[sens["fp"] == "Morgan"].merge(
        ref, on=["dataset", "scheme", "seed", "model", "metric"], how="left"
    )
    print(f"Morgan @70% 与 D3 risk_coverage 的最大差异："
          f"{float(np.nanmax(np.abs(chk2['value'] - chk2['value_ref']))):.2e}")

    # ------------------------------------------------------------ 3. 与随机丢弃基线比较（Table S3）
    rand = risk[(risk["coverage"] == COVERAGE) & (risk["strategy"] == "random")][
        ["dataset", "scheme", "seed", "model", "metric", "value"]
    ].rename(columns={"value": "random_value"})
    merged = sens.merge(rand, on=["dataset", "scheme", "seed", "model", "metric"], how="left")
    if merged["random_value"].isna().any():
        print(f"[警告] {int(merged['random_value'].isna().sum())} 行缺少随机丢弃基线")
    merged["diff"] = merged["value"] - merged["random_value"]

    t5 = (merged.groupby(["dataset", "scheme", "fp", "metric"], as_index=False)
          .agg(n_combos=("value", "size"),
               mean_ad=("value", "mean"),
               mean_random=("random_value", "mean"),
               mean_diff=("diff", "mean"),
               median_diff=("diff", "median"),
               win_rate=("diff", lambda s: float((s < 0).mean()))))
    t5["relative_diff_pct"] = 100.0 * t5["mean_diff"] / t5["mean_random"]
    t5.to_csv(RES / "tableS_fingerprint_sensitivity.csv", index=False)
    print(f"tableS_fingerprint_sensitivity.csv：{len(t5)} 行")

    # ------------------------------------------------------------ 4. 相似度相关
    corr_rows = []
    pairs = [("Morgan", "MACCS"), ("Morgan", "Combined"), ("MACCS", "Combined")]
    for (dataset, scheme, seed), g in sim.groupby(["dataset", "scheme", "seed"], sort=True):
        piv = g.pivot(index="idx", columns="fp", values="max_sim")
        for a, b in pairs:
            corr_rows.append({
                "dataset": dataset,
                "scheme": scheme,
                "seed": int(seed),
                "fp_pair": f"{a}-{b}",
                "spearman": float(spearmanr(piv[a], piv[b]).statistic),
            })

    corr = pd.DataFrame(corr_rows)
    corr_table = (corr.groupby(["dataset", "scheme", "fp_pair"], as_index=False)
                  .agg(mean_spearman=("spearman", "mean"),
                       min_spearman=("spearman", "min"),
                       max_spearman=("spearman", "max"),
                       n_seeds=("spearman", "size")))
    corr_table.to_csv(RES / "ad_similarity_correlation.csv", index=False)
    print(f"ad_similarity_correlation.csv：{len(corr_table)} 行")

    # ------------------------------------------------------------ 终端摘要
    print("\nTable S3（70% 覆盖率，按数据集 × 划分 × 指纹汇总）：")
    show = t5.sort_values(["metric", "dataset", "scheme", "fp"])
    print(show[["dataset", "scheme", "fp", "metric", "mean_ad", "mean_random",
                "mean_diff", "relative_diff_pct", "win_rate"]].round(4).to_string(index=False))
    print("\n平均 Spearman 相关：")
    print(corr.groupby("fp_pair")["spearman"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
