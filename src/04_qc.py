"""D1 质检：数据、特征、骨架、划分。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SPL = ROOT / "data" / "splits"
RES = ROOT / "results"

SEEDS = [0, 1, 2]
SCHEMES = ["random", "scaffold"]

DATASETS = {
    "caco2_wang": "regression",
    "bioavailability_ma": "classification",
    "bbb_martins": "classification",
    "clintox": "classification",
    "ames": "classification",
    "cyp3a4_veith": "classification",
}

rows: list[dict] = []


def rec(category, check, dataset, ok, detail=""):
    rows.append({"category": category, "check": check, "dataset": dataset,
                 "status": "PASS" if ok else "FAIL", "detail": detail})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_dataset(name, task, table1):
    meta_path = PROC / f"{name}_meta.parquet"
    if not meta_path.exists():
        rec("data", "meta_exists", name, False, "缺少 meta 文件")
        return 0

    meta = pd.read_parquet(meta_path)
    n = len(meta)
    y = meta["y"].to_numpy()
    scaf = np.array([
                f"__acyclic_{i}__"
                if str(s).strip() == "" or str(s).strip().lower() == "nan"
                else str(s).strip()
                for i, s in enumerate(meta["scaffold"].tolist())
            ], dtype=object)

    rec("data", "n_nonempty", name, n > 0, f"n={n}")

    if task == "classification":
        vals = set(np.unique(y).tolist())
        rec("data", "label_binary", name, vals.issubset({0, 1}), f"取值 {sorted(vals)}")
        pos = float(np.mean(y))
        rec("data", "pos_rate_reasonable", name, 0.05 <= pos <= 0.95, f"正例率 {pos:.3f}")
    else:
        rec("data", "label_finite", name, bool(np.isfinite(y).all()),
            f"范围 [{y.min():.2f}, {y.max():.2f}]")
        rec("data", "label_has_variance", name, float(np.std(y)) > 0,
            f"sd={np.std(y):.3f}")

    rec("data", "smiles_unique", name, bool(meta["smiles"].is_unique), "规范 SMILES 无重复")

    n_scaf = int(meta["scaffold"].nunique())
    rec("data", "scaffolds_lt_n", name, n_scaf < n, f"骨架 {n_scaf} / 分子 {n}")
    n_empty = int(meta["scaffold"].isna().sum()) + int(
        (meta["scaffold"].astype(str).str.strip() == "").sum()
    )
    rec("data", "empty_scaffold_info", name, True, f"无环分子（空骨架）{n_empty} 个")

    if table1 is not None and not table1.empty:
        row = table1[table1["dataset"] == name]
        if not row.empty:
            rec("data", "table1_n_match", name,
                int(row.iloc[0]["n_final"]) == n,
                f"table1={int(row.iloc[0]['n_final'])} meta={n}")
            if "n_scaffolds" in row.columns and not pd.isna(row.iloc[0]["n_scaffolds"]):
                rec("data", "table1_scaffolds_match", name,
                    int(row.iloc[0]["n_scaffolds"]) == n_scaf,
                    f"table1={int(row.iloc[0]['n_scaffolds'])} meta={n_scaf}")

    # ---------- 特征 ----------
    npz_path = PROC / f"{name}_X.npz"
    if not npz_path.exists():
        rec("feature", "features_exist", name, False, "缺少 _X.npz")
    else:
        z = np.load(npz_path)
        m, a = z["morgan"], z["maccs"]
        rec("feature", "shape", name,
            m.shape == (n, 2048) and a.shape == (n, 167),
            f"morgan={m.shape}, maccs={a.shape}")
        rec("feature", "dtype_uint8", name,
            m.dtype == np.uint8 and a.dtype == np.uint8, f"{m.dtype}, {a.dtype}")
        vals = set(np.unique(m).tolist()) | set(np.unique(a).tolist())
        rec("feature", "binary_values", name, vals.issubset({0, 1}),
            f"取值 {sorted(vals)}")

        on_bits = m.sum(axis=1)
        mean_bits = float(on_bits.mean())
        rec("feature", "morgan_density", name, 5 <= mean_bits <= 200,
            f"平均 {mean_bits:.1f} 个 1（每分子）")
        rec("feature", "no_zero_rows", name, bool((on_bits == 0).sum() == 0),
            f"全 0 行 {(on_bits == 0).sum()} 个")

        maccs_bits = a.sum(axis=1)
        rec("feature", "maccs_density", name, 1 <= float(maccs_bits.mean()) <= 120,
            f"平均 {float(maccs_bits.mean()):.1f} 个 1")

    # ---------- 划分 ----------
    for scheme in SCHEMES:
        issues = []
        sizes = []
        overlap_tt, overlap_tv, overlap_vt = [], [], []
        both_classes = True

        for seed in SEEDS:
            p = SPL / f"{name}_{scheme}_seed{seed}.json"
            if not p.exists():
                issues.append(f"缺 seed{seed}")
                continue

            d = json.loads(p.read_text(encoding="utf-8"))
            tr = np.asarray(d["train"])
            va = np.asarray(d["val"])
            te = np.asarray(d["test"])
            allidx = np.concatenate([tr, va, te])

            if len(allidx) != n or len(np.unique(allidx)) != n:
                issues.append(f"seed{seed} 索引不完整/重复")
            if allidx.min() < 0 or allidx.max() >= n:
                issues.append(f"seed{seed} 索引越界")

            sizes.append((len(tr), len(va), len(te)))
            tr_s, va_s, te_s = set(scaf[tr]), set(scaf[va]), set(scaf[te])
            overlap_tt.append(len(tr_s & te_s))
            overlap_tv.append(len(tr_s & va_s))
            overlap_vt.append(len(va_s & te_s))

            if task == "classification":
                for arr in (tr, va, te):
                    if len(np.unique(y[arr])) < 2:
                        both_classes = False

        rec("split", f"{scheme}_files_complete", name, len(issues) == 0,
            "无问题" if not issues else "; ".join(issues))

        if sizes:
            tr_mean = float(np.mean([s[0] for s in sizes])) / n
            va_mean = float(np.mean([s[1] for s in sizes])) / n
            te_mean = float(np.mean([s[2] for s in sizes])) / n
            rec("split", f"{scheme}_ratio", name, 0.65 <= tr_mean <= 0.90,
                f"train={tr_mean:.3f}, val={va_mean:.3f}, test={te_mean:.3f}")
            rec("split", f"{scheme}_val_test_nonempty", name,
                all(s[1] > 0 and s[2] > 0 for s in sizes), "各 seed 验证/测试均非空")
            balanced = all(
                0.70 <= s[0] / n <= 0.88
                and 0.05 <= s[1] / n <= 0.18
                and 0.05 <= s[2] / n <= 0.18
                for s in sizes
            )
            rec("split", f"{scheme}_per_seed_ratio", name, balanced,
                "各 seed 均在容差内" if balanced else "存在偏离 8:1:1 的 seed")

        if overlap_tt:
            if scheme == "scaffold":
                rec("split", "scaffold_overlap_zero", name,
                    max(overlap_tt) == 0 and max(overlap_tv) == 0 and max(overlap_vt) == 0,
                    f"train-test 最大重叠 {max(overlap_tt)}")
            else:
                rec("split", "random_overlap_info", name, True,
                    f"train-test 平均重叠 {np.mean(overlap_tt):.1f} 个骨架")

        if task == "classification":
            rec("split", f"{scheme}_both_classes", name, both_classes,
                "所有划分两侧均含两类" if both_classes else "存在只含一类的划分")

    return n


def main():
    t1_path = RES / "table1_dataset_summary.csv"
    table1 = pd.read_csv(t1_path) if t1_path.exists() else None
    if table1 is None:
        rec("data", "table1_exists", "ALL", False, "缺少 table1_dataset_summary.csv")

    total_n = 0
    for name, task in DATASETS.items():
        total_n += check_dataset(name, task, table1)

    rec("overall", "dataset_count", "ALL", len(DATASETS) == 6, f"{len(DATASETS)} 个数据集")
    rec("overall", "total_molecules", "ALL", 20000 <= total_n <= 30000,
        f"合计 {total_n:,} 个分子")

    manifest = []
    for p in sorted(list(PROC.glob("*.parquet")) + list(PROC.glob("*.npz"))
                    + list(PROC.glob("*.csv")) + list(SPL.glob("*.json"))):
        manifest.append({"file": p.relative_to(ROOT).as_posix(),
                         "bytes": p.stat().st_size, "sha256": sha256(p)})
    pd.DataFrame(manifest).to_csv(RES / "processed_files_sha256.csv", index=False)

    report = pd.DataFrame(rows)
    report.to_csv(RES / "qc_report.csv", index=False)

    n_fail = int((report["status"] == "FAIL").sum())
    lines = ["# D1 质检报告", "",
             f"- 检查项：{len(report)}",
             f"- 通过：{len(report) - n_fail}",
             f"- 失败：{n_fail}", "", "## 失败项", ""]
    fails = report[report["status"] == "FAIL"]
    if fails.empty:
        lines.append("无。")
    else:
        for _, r in fails.iterrows():
            lines.append(f"- {r['dataset']} / {r['check']}：{r['detail']}")
    (RES / "qc_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"共检查 {len(report)} 项，失败 {n_fail} 项")
    if n_fail:
        print(fails.to_string(index=False))
    else:
        print("全部通过。")
    print(f"\n报告：{RES / 'qc_report.md'} / qc_report.csv")
    print(f"校验和：{RES / 'processed_files_sha256.csv'}")


if __name__ == "__main__":
    main()