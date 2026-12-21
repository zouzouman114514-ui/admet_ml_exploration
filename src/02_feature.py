"""S4：分子指纹与骨架（D1）。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

DATASETS = [
    "caco2_wang", "bioavailability_ma", "bbb_martins",
    "clintox", "ames", "cyp3a4_veith",
]


def featurize(smiles):
    """返回 (Morgan 2048 位, MACCS 167 位)；解析失败返回 (None, None)。"""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None

    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    maccs = MACCSkeys.GenMACCSKeys(mol)

    m = np.zeros(2048, dtype=np.int8)
    a = np.zeros(167, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(morgan, m)
    DataStructs.ConvertToNumpyArray(maccs, a)
    return m.astype(np.uint8), a.astype(np.uint8)


def main():
    scaf_rows = []
    for name in DATASETS:
        path = PROC / f"{name}.csv"
        if not path.exists():
            print(f"[跳过] 找不到 {path}")
            continue

        df = pd.read_csv(path)

        # 01_clean 已经算过骨架；如果列不存在则补算
        if "scaffold" not in df.columns:
            df["scaffold"] = [
                MurckoScaffold.MurckoScaffoldSmiles(
                    mol=Chem.MolFromSmiles(str(s)), includeChirality=False
                )
                for s in df["smiles"]
            ]

        feats = [featurize(s) for s in df["smiles"]]
        ok = np.array([f[0] is not None for f in feats])
        if not ok.all():
            print(f"[警告] {name}: {int((~ok).sum())} 条无法解析，已剔除")
            df = df.loc[ok].reset_index(drop=True)
            feats = [f for f in feats if f[0] is not None]

        X_morgan = np.stack([f[0] for f in feats]).astype(np.uint8)
        X_maccs = np.stack([f[1] for f in feats]).astype(np.uint8)

        np.savez_compressed(
            PROC / f"{name}_X.npz",
            morgan=X_morgan,
            maccs=X_maccs,
        )
        meta = df[["drug_id", "smiles", "scaffold", "y"]].copy()
        meta.to_parquet(PROC / f"{name}_meta.parquet", index=False)

        n_scaf = int(meta["scaffold"].nunique())
        scaf_rows.append({"dataset": name, "n_scaffolds": n_scaf})
        print(f"{name:20s} n={len(df):6d} morgan={X_morgan.shape} "
              f"maccs={X_maccs.shape} scaffolds={n_scaf}")

    # 把骨架数并进 Table 1
    summary_path = RES / "table1_dataset_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        summary = summary.drop(columns=[c for c in ["n_scaffolds"] if c in summary.columns])
        summary = summary.merge(pd.DataFrame(scaf_rows), on="dataset", how="left")
        summary.to_csv(summary_path, index=False)
        print("\n已把 n_scaffolds 合并进 results/table1_dataset_summary.csv")


if __name__ == "__main__":
    main()