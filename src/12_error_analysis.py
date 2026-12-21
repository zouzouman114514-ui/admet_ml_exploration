"""D4 步骤 3：高误差样本 / 异常点检查（描述性分析）。

回归：
    每个 (dataset, scheme, seed, model) 的测试集按 |y - y_pred| 从大到小，
    取最大的 1%（至少 1 个）作为“高误差样本”。
分类：
    高置信度错分 = (p >= 0.9 且 y = 0) 或 (p <= 0.1 且 y = 1)。

输出：
    results/error_summary.csv    按数据集 × 划分汇总的数量、比例、平均 max_sim
    results/error_examples.csv   Caco2 误差最大的 10 个样本 + 分类每数据集 2 个高置信错分样本
    results/error_examples_all.csv  （可选）所有被标记样本，便于复查

用法：
    python src/12_error_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}
DS_ORDER = ["caco2_wang", "bioavailability_ma", "bbb_martins", "clintox", "ames", "cyp3a4_veith"]
SCHEMES = ["ALL", "random", "scaffold"]
TOPK_FRAC = 0.01
HIGH_CONF = 0.9
LOW_CONF = 0.1


def main() -> None:
    preds = pd.read_parquet(RES / "predictions.parquet")
    preds = preds[preds["part"] == "test"].copy()
    sim = pd.read_parquet(RES / "ad_similarity.parquet")
    merged = preds.merge(sim, on=["dataset", "scheme", "seed", "part", "idx"], how="left")
    if merged["max_sim"].isna().any():
        print(f"[警告] {int(merged['max_sim'].isna().sum())} 条预测缺少 max_sim")

    merged["task"] = merged["dataset"].map(DATASETS)
    merged["abs_error"] = (merged["y_pred"] - merged["y_true"]).abs()
    y = merged["y_true"].to_numpy()
    p = merged["y_pred"].to_numpy(dtype=float)
    is_cls = (merged["task"] == "classification").to_numpy()

    # 分类：高置信度（无论对错）与高置信度错分
    merged["high_conf"] = is_cls & ((p >= HIGH_CONF) | (p <= LOW_CONF))
    merged["flagged"] = is_cls & (
        ((p >= HIGH_CONF) & (y == 0)) | ((p <= LOW_CONF) & (y == 1))
    )

    # 回归：每个组合取绝对误差最大的 1%（至少 1 个）
    for _, g in merged[merged["task"] == "regression"].groupby(
        ["dataset", "scheme", "seed", "model"], sort=True
    ):
        n = len(g)
        k = max(1, int(np.ceil(TOPK_FRAC * n)))
        top_idx = g["abs_error"].nlargest(k).index
        merged.loc[top_idx, "flagged"] = True

    merged["confidence"] = np.where(is_cls, np.maximum(p, 1.0 - p), np.nan)

    # ------------------------------------------------------------ 1. 汇总
    rows = []
    for ds in DS_ORDER:
        task = DATASETS[ds]
        d = merged[merged["dataset"] == ds]
        for scheme in SCHEMES:
            g = d if scheme == "ALL" else d[d["scheme"] == scheme]
            flag = g["flagged"].to_numpy()
            n_pred = len(g)
            n_flag = int(flag.sum())
            n_high_conf = int(g["high_conf"].sum()) if task == "classification" else np.nan
            rows.append({
                "error_type": "classification_high_conf_wrong" if task == "classification"
                else "regression_top1pct_abs_error",
                "flag_rule": ("p>=0.9 & y=0 或 p<=0.1 & y=1" if task == "classification"
                              else "每个 (scheme,seed,model) 取 |error| 最大 1%，至少 1 个"),
                "task": task,
                "dataset": ds,
                "scheme": scheme,
                "n_pred_rows": n_pred,
                "n_flagged_rows": n_flag,
                "share_flagged": n_flag / n_pred if n_pred else np.nan,
                "n_unique_flagged": int(g.loc[flag, "idx"].nunique()) if n_flag else 0,
                "n_high_conf": n_high_conf,
                "high_conf_error_rate": (n_flag / n_high_conf) if (task == "classification" and n_high_conf) else np.nan,
                "mean_max_sim_flagged": float(g.loc[flag, "max_sim"].mean()) if n_flag else np.nan,
                "mean_max_sim_all": float(g["max_sim"].mean()),
                "delta_max_sim": (float(g.loc[flag, "max_sim"].mean()) - float(g["max_sim"].mean())) if n_flag else np.nan,
            })

    summary = pd.DataFrame(rows)
    task_order = {"classification": 0, "regression": 1}
    scheme_order = {"ALL": 0, "random": 1, "scaffold": 2}
    ds_order = {d: i for i, d in enumerate(DS_ORDER)}
    summary["_task"] = summary["task"].map(task_order)
    summary["_scheme"] = summary["scheme"].map(scheme_order)
    summary["_ds"] = summary["dataset"].map(ds_order)
    summary = summary.sort_values(["_task", "_ds", "_scheme"]).drop(columns=["_task", "_ds", "_scheme"])
    summary.to_csv(RES / "error_summary.csv", index=False)

    print("error_summary.csv：", summary.shape)
    show_cols = ["task", "dataset", "scheme", "n_pred_rows", "n_flagged_rows",
                 "share_flagged", "mean_max_sim_flagged", "mean_max_sim_all", "delta_max_sim"]
    print(summary[show_cols].round(4).to_string(index=False))
    print("\nclassification 高置信度错分率：")
    cs = summary[summary["task"] == "classification"][
        ["dataset", "scheme", "n_high_conf", "n_flagged_rows", "high_conf_error_rate"]
    ]
    print(cs.round(4).to_string(index=False))

    # ------------------------------------------------------------ 2. 样本明细
    meta_rows = []
    for ds in DS_ORDER:
        md = pd.read_parquet(PROC / f"{ds}_meta.parquet").reset_index().rename(columns={"index": "idx"})
        md["dataset"] = ds
        meta_rows.append(md[["dataset", "idx", "drug_id", "smiles", "scaffold"]])
    meta = pd.concat(meta_rows, ignore_index=True)

    flagged = merged[merged["flagged"]].merge(meta, on=["dataset", "idx"], how="left")
    flagged = flagged.sort_values(["task", "dataset", "abs_error"], ascending=[True, True, False])

    # 回归：误差最大的 10 个
    reg = flagged[flagged["task"] == "regression"].sort_values("abs_error", ascending=False).head(10)

    # 分类：每个数据集取 confidence 最高的 2 个（共约 10 个）
    cls = flagged[flagged["task"] == "classification"].sort_values(
        ["dataset", "confidence"], ascending=[True, False]
    )
    cls_sel = cls.groupby("dataset", sort=False, group_keys=False).head(2)
    if len(cls_sel) < 10:
        rest = cls.drop(cls_sel.index).sort_values("confidence", ascending=False).head(10 - len(cls_sel))
        cls_sel = pd.concat([cls_sel, rest])

    examples = pd.concat([reg, cls_sel], ignore_index=True)
    examples["error_type"] = np.where(examples["task"] == "regression",
                                      "regression_top1pct_abs_error",
                                      "classification_high_conf_wrong")
    examples = examples[[
        "error_type", "dataset", "scheme", "seed", "model", "idx", "drug_id", "smiles",
        "scaffold", "y_true", "y_pred", "abs_error", "confidence", "max_sim",
    ]]
    examples.to_csv(RES / "error_examples.csv", index=False)

    # 可选：全部被标记样本，便于复查
    flagged_out = flagged[[
        "task", "dataset", "scheme", "seed", "model", "idx", "drug_id", "smiles",
        "scaffold", "y_true", "y_pred", "abs_error", "confidence", "max_sim",
    ]].sort_values(["task", "dataset", "scheme", "seed", "model", "abs_error"],
                   ascending=[True, True, True, True, True, False])
    flagged_out.to_csv(RES / "error_examples_all.csv", index=False)

    print(f"\nerror_examples.csv：{len(examples)} 行（回归 {len(reg)} + 分类 {len(cls_sel)}）")
    print(f"error_examples_all.csv：{len(flagged_out)} 行（全部被标记样本）")

    print("\n回归误差最大的 5 个：")
    print(reg[["dataset", "scheme", "seed", "model", "y_true", "y_pred",
               "abs_error", "max_sim", "drug_id"]].head(5).round(3).to_string(index=False))
    print("\n分类高置信度错分示例（前 5 个）：")
    print(cls_sel[["dataset", "scheme", "seed", "model", "y_true", "y_pred",
                   "confidence", "max_sim", "drug_id"]].head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
