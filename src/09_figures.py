"""D3 步骤 4：Fig 1–4。

输入：
    results/metrics.csv
    results/calibrated_predictions.parquet
    results/risk_coverage.csv
    results/ad_bins.csv

输出（figures/ 下，各含 pdf 与 png）：
    fig1_performance_drop
    fig2_reliability
    fig3_risk_coverage
    fig4_error_vs_similarity
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DS_ORDER = [
    "caco2_wang",
    "bioavailability_ma",
    "bbb_martins",
    "clintox",
    "ames",
    "cyp3a4_veith",
]
DS_LABEL = {
    "caco2_wang": "Caco2_Wang",
    "bioavailability_ma": "Bioavailability_Ma",
    "bbb_martins": "BBB_Martins",
    "clintox": "ClinTox",
    "ames": "AMES",
    "cyp3a4_veith": "CYP3A4_Veith",
}
MODEL_ORDER = ["linear", "rf", "et", "xgb", "knn"]
MODEL_LABEL = {
    "linear": "Linear",
    "rf": "RF",
    "et": "ExtraTrees",
    "xgb": "XGBoost",
    "knn": "kNN",
}


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}.pdf / .png")


def ece_score(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def reliability_points(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        xs.append(float(y_prob[m].mean()))
        ys.append(float(y_true[m].mean()))
    return xs, ys


def fig1():
    metrics = pd.read_csv(RES / "metrics.csv")
    mat = np.full((len(DS_ORDER), len(MODEL_ORDER)), np.nan)
    for i, ds in enumerate(DS_ORDER):
        metric = "R2" if ds == "caco2_wang" else "ROC_AUC"
        sub = metrics[(metrics["dataset"] == ds) & (metrics["metric"] == metric)]
        piv = sub.pivot_table(index="model", columns="scheme", values="value")
        for j, model in enumerate(MODEL_ORDER):
            if model in piv.index and {"random", "scaffold"} <= set(piv.columns):
                mat[i, j] = piv.loc[model, "random"] - piv.loc[model, "scaffold"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    vmax = float(np.nanmax(np.abs(mat)))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
    ax.set_yticks(range(len(DS_ORDER)))
    ax.set_yticklabels([DS_LABEL[d] for d in DS_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="Δ (random − scaffold)")
    ax.set_title("Performance drop under scaffold split\n(mean over 3 seeds; positive = random better)",
                 fontsize=11)
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset")
    fig.tight_layout()
    save(fig, "fig1_performance_drop")


def fig2():
    cal = pd.read_parquet(RES / "calibrated_predictions.parquet")
    datasets = ["cyp3a4_veith", "bbb_martins"]
    cols = [("p_raw", "Raw", "#555555"),
            ("p_platt", "Platt", "#1f77b4"),
            ("p_isotonic", "Isotonic", "#c0392b")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, ds in zip(axes, datasets):
        sub = cal[(cal["dataset"] == ds) & (cal["scheme"] == "scaffold")
                  & (cal["model"] == "xgb")]
        for col, label, color in cols:
            y = sub["y_true"].to_numpy()
            p = sub[col].to_numpy(dtype=float)
            xs, ys = reliability_points(y, p)
            ece = ece_score(y, p)
            ax.plot(xs, ys, marker="o", ms=4, lw=1.4, color=color,
                    label=f"{label} (pooled ECE={ece:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="Perfect")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
        ax.set_title(f"{DS_LABEL[ds]} (scaffold, XGBoost, 3 seeds pooled)")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.grid(alpha=0.25)

    fig.suptitle("Reliability diagrams before and after calibration", fontsize=12)
    fig.tight_layout()
    save(fig, "fig2_reliability")


def fig3():
    risk = pd.read_csv(RES / "risk_coverage.csv")
    panels = [
        ("caco2_wang", "RMSE", "Caco2_Wang (RMSE)"),
        ("cyp3a4_veith", "Brier", "CYP3A4_Veith (Brier)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (ds, metric, title) in zip(axes, panels):
        sub = risk[(risk["dataset"] == ds) & (risk["scheme"] == "scaffold")
                   & (risk["metric"] == metric)]
        for strategy, label, color, ls in [("ad", "AD", "#1f77b4", "-"),
                                           ("random", "Random", "#7f7f7f", "--")]:
            s = sub[sub["strategy"] == strategy]
            g = s.groupby("coverage")["value"]
            mean = g.mean()
            std = g.std()
            ax.plot(mean.index, mean.to_numpy(), marker="o", ms=4, lw=1.5,
                    color=color, ls=ls, label=label)
            ax.fill_between(mean.index, mean - std, mean + std,
                            color=color, alpha=0.15)
        ax.set_xlabel("Coverage (fraction of test set retained)")
        ax.set_ylabel(f"{metric} (lower is better)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.25)

    fig.suptitle("Risk–coverage curves: applicability-domain filtering vs random dropping\n"
                 "(scaffold split, mean ± SD over 5 models × 3 seeds)", fontsize=11)
    fig.tight_layout()
    save(fig, "fig3_risk_coverage")


def fig4():
    bins = pd.read_csv(RES / "ad_bins.csv")
    panels = [
        ("caco2_wang", "RMSE", "Caco2_Wang (RMSE)"),
        ("cyp3a4_veith", "Brier", "CYP3A4_Veith (Brier)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (ds, metric, title) in zip(axes, panels):
        sub = bins[(bins["dataset"] == ds) & (bins["scheme"] == "scaffold")
                   & (bins["metric"] == metric)]
        g = (sub.groupby("bin")
             .agg(mean_sim=("mean_sim", "mean"),
                  error=("value", "mean"),
                  sd=("value", "std"))
             .reset_index()
             .sort_values("mean_sim"))
        ax.errorbar(g["mean_sim"], g["error"], yerr=g["sd"],
                    fmt="o-", capsize=3, color="#1f77b4", lw=1.5)
        for _, r in g.iterrows():
            ax.annotate(str(r["bin"]), (r["mean_sim"], r["error"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_xlabel("Mean max Tanimoto similarity to training set")
        ax.set_ylabel(f"{metric} (lower is better)")
        ax.set_title(title)
        ax.grid(alpha=0.25)

    fig.suptitle("Error vs similarity bin (scaffold split, mean ± SD over 5 models × 3 seeds)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "fig4_error_vs_similarity")


def main():
    fig1()
    fig2()
    fig3()
    fig4()
    print(f"\n全部图已输出到 {FIG}")


if __name__ == "__main__":
    main()
