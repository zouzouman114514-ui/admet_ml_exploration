"""S5：数据划分（D1）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SPL = ROOT / "data" / "splits"
RES = ROOT / "results"
SPL.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2]
FRACS = (0.8, 0.1, 0.1)

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}


def can_stratify(y, min_count=2):
    _, counts = np.unique(y, return_counts=True)
    return len(counts) == 2 and counts.min() >= min_count


def random_split(y, task, seed):
    """80/10/10；分类时尽量分层，分层失败退回普通随机。"""
    idx = np.arange(len(y))
    strat = y if (task == "classification" and can_stratify(y, 6)) else None
    try:
        tr, rest = train_test_split(
            idx, test_size=0.2, random_state=seed, stratify=strat
        )
        strat2 = y[rest] if (strat is not None and can_stratify(y[rest], 2)) else None
        va, te = train_test_split(
            rest, test_size=0.5, random_state=seed, stratify=strat2
        )
    except ValueError:
        tr, rest = train_test_split(idx, test_size=0.2, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, random_state=seed)
    return np.asarray(tr), np.asarray(va), np.asarray(te)


def scaffold_split(scaffolds, seed):
    groups = {}
    for i, s in enumerate(scaffolds):
        key = str(s).strip()
        if key == "" or key.lower() == "nan":
            key = f"__acyclic_{i}__"
        groups.setdefault(key, []).append(i)

    items = list(groups.items())
    rng = np.random.default_rng(seed)
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    n = len(scaffolds)
    targets = np.array(FRACS, dtype=float) * n
    counts = np.zeros(3, dtype=float)
    out = [[], [], []]
    for _, idxs in items:
        j = int(np.argmax(targets - counts))
        out[j].extend(idxs)
        counts[j] += len(idxs)
    return tuple(np.asarray(x) for x in out)


def main():
    rows = []
    for name, task in DATASETS.items():
        meta = pd.read_parquet(PROC / f"{name}_meta.parquet")
        n = len(meta)
        y = meta["y"].to_numpy()
        scaf = np.array([
            f"__acyclic_{i}__"
            if str(s).strip() == "" or str(s).strip().lower() == "nan"
            else str(s).strip()
            for i, s in enumerate(meta["scaffold"].tolist())
        ], dtype=object)

        for scheme in ["random", "scaffold"]:
            for seed in SEEDS:
                if scheme == "random":
                    tr, va, te = random_split(y, task, seed)
                else:
                    tr, va, te = scaffold_split(scaf, seed)

                assert len(tr) + len(va) + len(te) == n, "索引不完整"
                assert len(np.unique(np.concatenate([tr, va, te]))) == n, "索引重复"

                payload = {
                    "dataset": name, "scheme": scheme, "seed": int(seed), "n": int(n),
                    "train": tr.tolist(), "val": va.tolist(), "test": te.tolist(),
                }
                with (SPL / f"{name}_{scheme}_seed{seed}.json").open("w", encoding="utf-8") as f:
                    json.dump(payload, f)

                tr_set, va_set, te_set = set(scaf[tr]), set(scaf[va]), set(scaf[te])
                pos = lambda a: float(y[a].mean()) if task == "classification" else np.nan

                rows.append({
                    "dataset": name, "task": task, "scheme": scheme, "seed": seed,
                    "n": n, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                    "overlap_train_test": len(tr_set & te_set),
                    "overlap_train_val": len(tr_set & va_set),
                    "pos_train": round(pos(tr), 4) if task == "classification" else np.nan,
                    "pos_val": round(pos(va), 4) if task == "classification" else np.nan,
                    "pos_test": round(pos(te), 4) if task == "classification" else np.nan,
                })

        print(f"{name:20s} 完成：6 份划分（2 scheme × 3 seed）")

    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "split_summary.csv", index=False)
    print("\n划分汇总已保存：results/split_summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()