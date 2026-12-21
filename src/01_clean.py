"""S3：读入与清洗六个 ADMET 数据集（D1）。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")          # 想看到解析报错就注释掉这行

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
PROC.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "caco2_wang":         {"task": "regression",     "label": "Y"},
    "bioavailability_ma": {"task": "classification", "label": "Y"},
    "bbb_martins":        {"task": "classification", "label": "Y"},
    "clintox":            {"task": "classification", "label": "CT_TOX"},
    "ames":               {"task": "classification", "label": "Y"},
    "cyp3a4_veith":       {"task": "classification", "label": "Y"},
}


def find_col(df, candidates):
    """按候选名做大小写不敏感匹配。"""
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def parse_smiles(smi):
    """返回 (规范化SMILES, Murcko骨架)；解析失败返回 (None, None)。"""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None, None
    canonical = Chem.MolToSmiles(mol, canonical=True)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return canonical, scaffold


def main():
    rows = []
    for name, cfg in DATASETS.items():
        path = RAW / f"{name}.csv"
        if not path.exists():
            print(f"[跳过] 找不到 {path}")
            continue

        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        n_raw = len(df)

        smiles_col = find_col(df, ["Drug", "smiles", "SMILES", "smiles_string"])
        label_col = find_col(df, [cfg["label"], "Y", "y", "label", "CT_TOX"])
        id_col = find_col(df, ["Drug_ID", "drug_id", "id", "mol_id"])
        if smiles_col is None or label_col is None:
            print(f"[错误] {name} 列名异常：{df.columns.tolist()}")
            continue

        s = df.rename(columns={smiles_col: "smiles_raw", label_col: "y"}).copy()
        s["drug_id"] = s[id_col].astype(str) if id_col else range(len(s))

        # 1) 标签缺失
        s["y"] = pd.to_numeric(s["y"], errors="coerce")
        s = s.dropna(subset=["y"]).copy()
        n_label_ok = len(s)

        # 2) SMILES 缺失 / 空串
        s["smiles_raw"] = s["smiles_raw"].astype(str).str.strip()
        s = s[(s["smiles_raw"] != "") & (s["smiles_raw"].str.lower() != "nan")]
        n_smiles_nonempty = len(s)

        # 3) RDKit 解析 + 规范化 + 骨架
        parsed = s["smiles_raw"].apply(parse_smiles)
        s["smiles"] = [p[0] for p in parsed]
        s["scaffold"] = [p[1] for p in parsed]
        s = s.dropna(subset=["smiles"]).copy()
        n_parsed = len(s)

        # 4) 同一规范 SMILES 标签冲突 -> 整组剔除
        s["y"] = s["y"].astype(float)
        nunique = s.groupby("smiles")["y"].nunique()
        conflict_smiles = set(nunique[nunique > 1].index)
        n_conflict = len(conflict_smiles)
        if n_conflict:
            s = s[~s["smiles"].isin(conflict_smiles)].copy()

        # 5) 去重（保留首条）
        s = s.drop_duplicates(subset=["smiles"], keep="first").copy()

        # 6) 类型检查
        if cfg["task"] == "classification":
            vals = set(s["y"].unique())
            if not vals.issubset({0.0, 1.0}):
                print(f"[警告] {name} 标签不是 0/1：{sorted(vals)[:10]}")
            s["y"] = s["y"].astype(int)
            pos_rate = float(s["y"].mean())
        else:
            pos_rate = np.nan

        n_final = len(s)
        out = s[["drug_id", "smiles", "scaffold", "y"]].reset_index(drop=True)
        out.to_csv(PROC / f"{name}.csv", index=False)

        rows.append({
            "dataset": name, "task": cfg["task"], "label_col": label_col,
            "n_raw": n_raw, "n_label_ok": n_label_ok,
            "n_smiles_nonempty": n_smiles_nonempty, "n_parsed": n_parsed,
            "n_conflict": n_conflict, "n_final": n_final,
            "pos_rate": round(pos_rate, 4) if not np.isnan(pos_rate) else np.nan,
            "dropped": n_raw - n_final,
        })
        print(f"{name:20s} raw={n_raw:6d} parsed={n_parsed:6d} "
              f"conflict={n_conflict:3d} final={n_final:6d}")

    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "table1_dataset_summary.csv", index=False)
    print("\nTable 1 已保存：results/table1_dataset_summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()