"""D2 训练脚本：6 数据集 × 2 划分 × 3 种子 × 5 模型。

用法：
    python src/05_train.py
    python src/05_train.py --datasets caco2_wang --schemes random --seeds 0 --models all
    python src/05_train.py --force --datasets caco2_wang

输出：
    results/metrics.csv              长表，每个组合 4 行
    results/predictions.parquet      val/test 预测
    results/pred_cache/*.parquet     每组合缓存，用于断点续跑
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SPL = ROOT / "data" / "splits"
RES = ROOT / "results"
PRED_CACHE = RES / "pred_cache"

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}
MODELS = ["linear", "rf", "et", "xgb", "knn"]
METRICS = {
    "regression": ["RMSE", "MAE", "R2", "Spearman"],
    "classification": ["ROC_AUC", "PR_AUC", "Brier", "ECE"],
}
METRIC_COLS = [
    "dataset", "task", "scheme", "seed", "model",
    "n_train", "n_val", "n_test", "metric", "value", "seconds",
]
PRED_COLS = ["dataset", "scheme", "seed", "model", "part", "idx", "y_true", "y_pred"]


# ------------------------------------------------------------------ 数据
def load_dataset(name: str):
    task = DATASETS[name]
    z = np.load(PROC / f"{name}_X.npz")
    X = np.hstack([z["morgan"], z["maccs"]]).astype(np.uint8)
    meta = pd.read_parquet(PROC / f"{name}_meta.parquet")
    y = meta["y"].to_numpy()
    if task == "classification":
        y = y.astype(int)
    return X, y


def load_split(name: str, scheme: str, seed: int):
    path = SPL / f"{name}_{scheme}_seed{seed}.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    return (
        np.asarray(d["train"]),
        np.asarray(d["val"]),
        np.asarray(d["test"]),
    )


# ------------------------------------------------------------------ 模型
def build_model(task: str, name: str, seed: int, n_jobs: int = -1):
    if task == "regression":
        if name == "linear":
            return Ridge(alpha=1.0)
        if name == "rf":
            return RandomForestRegressor(
                n_estimators=300, max_features="sqrt", n_jobs=n_jobs, random_state=seed
            )
        if name == "et":
            return ExtraTreesRegressor(
                n_estimators=300, max_features="sqrt", n_jobs=n_jobs, random_state=seed
            )
        if name == "xgb":
            return XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.8,
                tree_method="hist", eval_metric="rmse",
                n_jobs=n_jobs, random_state=seed,
            )
        if name == "knn":
            return KNeighborsRegressor(n_neighbors=5, metric="jaccard", n_jobs=n_jobs)
    else:
        if name == "linear":
            return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        if name == "rf":
            return RandomForestClassifier(
                n_estimators=300, max_features="sqrt", n_jobs=n_jobs, random_state=seed
            )
        if name == "et":
            return ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", n_jobs=n_jobs, random_state=seed
            )
        if name == "xgb":
            return XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.8,
                tree_method="hist", eval_metric="logloss",
                n_jobs=n_jobs, random_state=seed,
            )
        if name == "knn":
            return KNeighborsClassifier(n_neighbors=5, metric="jaccard", n_jobs=n_jobs)
    raise ValueError(f"未知模型：{name}")


# ------------------------------------------------------------------ 指标
def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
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


def evaluate(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if task == "regression":
        return {
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)),
            "Spearman": float(spearmanr(y_true, y_pred).statistic),
        }

    y_true = np.asarray(y_true).astype(int)
    two_classes = len(np.unique(y_true)) == 2
    return {
        "ROC_AUC": float(roc_auc_score(y_true, y_pred)) if two_classes else np.nan,
        "PR_AUC": float(average_precision_score(y_true, y_pred)) if two_classes else np.nan,
        "Brier": float(brier_score_loss(y_true, y_pred)),
        "ECE": ece_score(y_true, y_pred),
    }


# ------------------------------------------------------------------ 单次拟合
def run_one(name, task, scheme, seed, model_name, X, y, X_bool, n_jobs: int = -1):
    tr, va, te = load_split(name, scheme, seed)
    model = build_model(task, model_name, seed, n_jobs)
    X_fit = X_bool if model_name == "knn" else X

    t0 = time.time()
    model.fit(X_fit[tr], y[tr])

    def predict(idx):
        if task == "classification":
            return model.predict_proba(X_fit[idx])[:, 1]
        return model.predict(X_fit[idx])

    p_val = predict(va)
    p_test = predict(te)
    seconds = time.time() - t0

    metrics = evaluate(task, y[te], p_test)

    parts = []
    for part, idx, pred in [("val", va, p_val), ("test", te, p_test)]:
        parts.append(pd.DataFrame({
            "dataset": name,
            "scheme": scheme,
            "seed": int(seed),
            "model": model_name,
            "part": part,
            "idx": idx.astype(int),
            "y_true": y[idx],
            "y_pred": pred,
        }))
    preds = pd.concat(parts, ignore_index=True)
    return metrics, preds, seconds


# ------------------------------------------------------------------ CLI
def expand(values, allowed, label):
    if "all" in values:
        return list(allowed)
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise SystemExit(f"{label} 含未知值 {unknown}，可选：{allowed}")
    return list(dict.fromkeys(values))


def main() -> None:
    ap = argparse.ArgumentParser(description="ADMET 主实验训练")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--schemes", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", default=["all"])
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--force", action="store_true", help="忽略已有结果，重算指定组合")
    ap.add_argument("--n-jobs", type=int, default=-1,
                    help="并行线程数；-1 为全部核心，遇到 joblib 权限问题时用 1")
    args = ap.parse_args()

    datasets = expand(args.datasets, list(DATASETS), "datasets")
    schemes = expand(args.schemes, ["random", "scaffold"], "schemes")
    models = expand(args.models, MODELS, "models")
    if "all" in args.seeds:
        seeds = [0, 1, 2]
    else:
        seeds = [int(s) for s in args.seeds]

    RES.mkdir(parents=True, exist_ok=True)
    PRED_CACHE.mkdir(parents=True, exist_ok=True)

    metrics_path = RES / "metrics.csv"
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        metrics_df["seed"] = metrics_df["seed"].astype(int)
    else:
        metrics_df = pd.DataFrame(columns=METRIC_COLS)

    # 已完成的组合：指标 4 行齐全，且缓存预测文件存在
    done = set()
    if not metrics_df.empty:
        sizes = metrics_df.groupby(["dataset", "scheme", "seed", "model"]).size()
        for key, cnt in sizes.items():
            cache = PRED_CACHE / f"{key[0]}_{key[1]}_seed{key[2]}_{key[3]}.parquet"
            if cnt == 4 and cache.exists():
                done.add(tuple(key))

    total = 0
    for name in datasets:
        task = DATASETS[name]
        combos = [(s, sd, m) for s in schemes for sd in seeds for m in models]
        todo = [c for c in combos if args.force or (name, c[0], c[1], c[2]) not in done]
        if not todo:
            print(f"[跳过] {name}：全部 {len(combos)} 个组合已完成")
            continue

        stage = time.time()
        X, y = load_dataset(name)
        X_bool = X.astype(bool) if any(m == "knn" for _, _, m in todo) else None
        print(f"\n===== {name}（n={len(y)}，待跑 {len(todo)} 个组合）=====")

        for scheme, seed, model_name in todo:
            t0 = time.time()
            metrics, preds, seconds = run_one(
                name, task, scheme, seed, model_name, X, y, X_bool, args.n_jobs
            )

            cache = PRED_CACHE / f"{name}_{scheme}_seed{seed}_{model_name}.parquet"
            preds.to_parquet(cache, index=False)

            mask = (
                (metrics_df["dataset"] == name)
                & (metrics_df["scheme"] == scheme)
                & (metrics_df["seed"] == seed)
                & (metrics_df["model"] == model_name)
            )
            metrics_df = metrics_df[~mask]

            n_train = len(load_split(name, scheme, seed)[0])
            new_rows = []
            for metric_name in METRICS[task]:
                new_rows.append({
                    "dataset": name,
                    "task": task,
                    "scheme": scheme,
                    "seed": int(seed),
                    "model": model_name,
                    "n_train": n_train,
                    "n_val": int(preds.loc[preds["part"] == "val"].shape[0]),
                    "n_test": int(preds.loc[preds["part"] == "test"].shape[0]),
                    "metric": metric_name,
                    "value": metrics[metric_name],
                    "seconds": round(seconds, 2),
                })
            metrics_df = pd.concat([metrics_df, pd.DataFrame(new_rows)], ignore_index=True)
            metrics_df.to_csv(metrics_path, index=False)

            total += 1
            print(f"  {scheme:8s} seed{seed} {model_name:6s} "
                  f"{seconds:7.1f}s  " +
                  "  ".join(f"{k}={v:.4g}" for k, v in metrics.items()))

        del X, X_bool, y
        print(f"  {name} 本批耗时 {time.time() - stage:.1f}s")

    # 汇总全部缓存为 predictions.parquet
    files = sorted(PRED_CACHE.glob("*.parquet"))
    if files:
        preds_all = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        preds_all = preds_all[PRED_COLS]
        preds_all = preds_all.sort_values(
            ["dataset", "scheme", "seed", "model", "part", "idx"]
        ).reset_index(drop=True)
        preds_all.to_parquet(RES / "predictions.parquet", index=False)
        print(f"\npredictions.parquet：{len(preds_all):,} 行，"
              f"{preds_all['dataset'].nunique()} 个数据集")

    print(f"metrics.csv：{len(metrics_df):,} 行")
    print(f"本次新完成 {total} 个组合")


if __name__ == "__main__":
    main()
