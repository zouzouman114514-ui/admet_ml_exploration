"""一次性生成全部补充图 S1–S15（PDF + PNG）与相关中间结果表。

用法（在项目根目录运行）:
    python src/13_supplementary_figures.py

输入: results/metrics.csv, calibrated_predictions.parquet, risk_coverage.csv, ad_bins.csv,
      seed_variability.csv, tableS_fingerprint_sensitivity.csv, error_summary.csv
输出:
    S1: 全部数据集×模型的主指标绝对值
    S2–S6: 全部 5 个分类数据集的可靠性曲线
    S7–S12: 全部 6 个数据集的适用域结果（两种划分）
    S13–S15: 种子波动、指纹敏感性、错误分析
    以及 results/reliability_all_pooled_metrics.csv、reliability_all_pooled_curves.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

REL_DS_ORDER = ["bioavailability_ma", "bbb_martins", "clintox", "ames", "cyp3a4_veith"]
REL_DS_LABEL = {
    "bioavailability_ma": "Bioavailability_Ma",
    "bbb_martins": "BBB_Martins",
    "clintox": "ClinTox",
    "ames": "AMES",
    "cyp3a4_veith": "CYP3A4_Veith",
}
MODEL_ORDER = ["linear", "rf", "et", "xgb", "knn"]
MODEL_LABEL = {"linear": "Linear", "rf": "RF", "et": "ExtraTrees", "xgb": "XGBoost", "knn": "kNN"}
SCHEME_ORDER = ["random", "scaffold"]
SCHEME_LABEL = {"random": "Random", "scaffold": "Scaffold"}

METHODS = [
    ("p_raw", "raw", "Raw", "#555555"),
    ("p_platt", "platt", "Platt", "#1f77b4"),
    ("p_isotonic", "isotonic", "Isotonic", "#c0392b"),
]
REL_OUT_BASE = {
    "bioavailability_ma": "figS2_reliability_bioavailability_ma",
    "bbb_martins": "figS3_reliability_bbb_martins",
    "clintox": "figS4_reliability_clintox",
    "ames": "figS5_reliability_ames",
    "cyp3a4_veith": "figS6_reliability_cyp3a4_veith",
}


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


def reliability_bins(y_true, y_prob, n_bins=10):
    """Return list of (bin, n, mean_pred, mean_true) for non-empty bins."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        rows.append((b + 1, int(m.sum()), float(y_prob[m].mean()), float(y_true[m].mean())))
    return rows


def brier_score(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def build_data():
    cal = pd.read_parquet(RES / "calibrated_predictions.parquet")
    metric_rows = []
    curve_rows = []
    for ds in REL_DS_ORDER:
        for scheme in SCHEME_ORDER:
            for model in MODEL_ORDER:
                sub = cal[(cal["dataset"] == ds) & (cal["scheme"] == scheme) & (cal["model"] == model)]
                if sub.empty:
                    raise ValueError(f"missing data: {ds}/{scheme}/{model}")
                for col, method, _label, _color in METHODS:
                    y = sub["y_true"].to_numpy()
                    p = sub[col].to_numpy(dtype=float)
                    ece = ece_score(y, p)
                    metric_rows.append({
                        "dataset": ds, "scheme": scheme, "model": model, "method": method,
                        "n": int(len(sub)), "ECE": ece, "Brier": brier_score(y, p),
                    })
                    for b, nb, mp, mt in reliability_bins(y, p):
                        curve_rows.append({
                            "dataset": ds, "scheme": scheme, "model": model, "method": method,
                            "bin": b, "n": nb, "mean_pred": mp, "mean_true": mt,
                        })
    metrics = pd.DataFrame(metric_rows)
    curves = pd.DataFrame(curve_rows)
    metrics.to_csv(RES / "reliability_all_pooled_metrics.csv", index=False)
    curves.to_csv(RES / "reliability_all_pooled_curves.csv", index=False)
    return cal, metrics


def plot_dataset(ds, cal, metrics):
    fig, axes = plt.subplots(2, 5, figsize=(20.5, 8.4), sharex=True, sharey=True)
    for r, scheme in enumerate(SCHEME_ORDER):
        for c, model in enumerate(MODEL_ORDER):
            ax = axes[r, c]
            sub = cal[(cal["dataset"] == ds) & (cal["scheme"] == scheme) & (cal["model"] == model)]
            eces = {}
            for col, method, _label, color in METHODS:
                y = sub["y_true"].to_numpy()
                p = sub[col].to_numpy(dtype=float)
                pts = reliability_bins(y, p)
                xs = [p[2] for p in pts]
                ys = [p[3] for p in pts]
                ax.plot(xs, ys, marker="o", ms=3.5, lw=1.4, color=color)
                ece = ece_score(y, p)
                eces[method] = ece
            ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1.0)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.22)
            ax.set_title(f"{MODEL_LABEL[model]} · {SCHEME_LABEL[scheme]}", fontsize=10)
            ax.text(0.03, 0.96, f"ECE R/P/I = {eces['raw']:.3f}/{eces['platt']:.3f}/{eces['isotonic']:.3f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.0)
            if r == 1:
                ax.set_xlabel("Mean predicted probability")
            if c == 0:
                ax.set_ylabel("Observed positive rate")

    handles = [Line2D([0], [0], color=c, lw=1.8, label=lab) for _col, _method, lab, c in METHODS]
    handles.append(Line2D([0], [0], color="gray", ls="--", lw=1.0, label="Perfect calibration"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"{REL_DS_LABEL[ds]} — reliability curves (3 seeds pooled; ECE order: Raw/Platt/Isotonic)",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0.04, 1, 0.985])
    base = REL_OUT_BASE[ds]
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", base)


from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

DS_ORDER = ["caco2_wang", "bioavailability_ma", "bbb_martins", "clintox", "ames", "cyp3a4_veith"]
DS_LABEL = {
    "caco2_wang": "Caco2_Wang", "bioavailability_ma": "Bioavailability_Ma",
    "bbb_martins": "BBB_Martins", "clintox": "ClinTox", "ames": "AMES", "cyp3a4_veith": "CYP3A4_Veith",
}
MODEL_ORDER = ["linear", "rf", "et", "xgb", "knn"]
MODEL_LABEL = {"linear": "Linear", "rf": "RF", "et": "ExtraTrees", "xgb": "XGBoost", "knn": "kNN"}
SCHEME_ORDER = ["random", "scaffold"]
SCHEME_LABEL = {"random": "Random", "scaffold": "Scaffold"}
# S7..S12 in the dataset order used below (Caco2, Bioavailability, BBB, ClinTox, AMES, CYP3A4)
DS_AD_BASE = {
    "caco2_wang": "figS7_ad_caco2_wang",
    "bioavailability_ma": "figS8_ad_bioavailability_ma",
    "bbb_martins": "figS9_ad_bbb_martins",
    "clintox": "figS10_ad_clintox",
    "ames": "figS11_ad_ames",
    "cyp3a4_veith": "figS12_ad_cyp3a4_veith",
}


def save(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def figS1_performance():
    m = pd.read_csv(RES / "metrics.csv")
    main = m[((m.task == "classification") & (m.metric == "ROC_AUC")) |
             ((m.task == "regression") & (m.metric == "R2"))].copy()
    g = main.groupby(["dataset", "scheme", "model"])["value"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.86, bottom=0.12, top=0.86, wspace=0.16)
    vmin, vmax = 0.35, 0.95
    im = None
    for ax, scheme in zip(axes, SCHEME_ORDER):
        p = g[g.scheme == scheme]
        mean = p.pivot(index="dataset", columns="model", values="mean").reindex(index=DS_ORDER, columns=MODEL_ORDER)
        sd = p.pivot(index="dataset", columns="model", values="std").reindex(index=DS_ORDER, columns=MODEL_ORDER)
        im = ax.imshow(mean.to_numpy(), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_LABEL[x] for x in MODEL_ORDER], fontsize=9)
        ax.set_yticks(range(len(DS_ORDER)))
        ax.set_yticklabels([DS_LABEL[x] for x in DS_ORDER], fontsize=9)
        ax.set_title(f"{SCHEME_LABEL[scheme]} split", fontsize=11)
        for i, ds in enumerate(DS_ORDER):
            for j, model in enumerate(MODEL_ORDER):
                ax.text(j, i, f"{mean.loc[ds, model]:.3f}\n±{sd.loc[ds, model]:.3f}",
                        ha="center", va="center", fontsize=7.4,
                        color="white" if mean.loc[ds, model] < 0.58 else "black")
    cax = fig.add_axes([0.885, 0.14, 0.014, 0.68])
    fig.colorbar(im, cax=cax, label="Main metric (ROC-AUC or R²)")
    fig.suptitle("All datasets × all models: main metric (mean ± SD over 3 seeds)", fontsize=12, y=0.98)
    save(fig, "figS1_performance_means_all")


def _plot_risk(ax, ds, scheme, metric):
    risk = pd.read_csv(RES / "risk_coverage.csv")
    sub = risk[(risk.dataset == ds) & (risk.scheme == scheme) & (risk.metric == metric)]
    handles = []
    for strategy, label, color, ls in [("ad", "AD", "#1f77b4", "-"), ("random", "Random", "#7f7f7f", "--")]:
        s = sub[sub.strategy == strategy]
        grp = s.groupby("coverage")["value"]
        mean, std = grp.mean().sort_index(), grp.std().sort_index()
        h, = ax.plot(mean.index, mean.to_numpy(), marker="o", ms=4, lw=1.5, color=color, ls=ls, label=label)
        handles.append(h)
        ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Coverage (fraction of test set retained)")
    ax.set_ylabel(f"{metric} (lower is better)")
    ax.grid(alpha=0.25)
    return handles


def _plot_bins(ax, ds, scheme, metric):
    bins = pd.read_csv(RES / "ad_bins.csv")
    sub = bins[(bins.dataset == ds) & (bins.scheme == scheme) & (bins.metric == metric)]
    grp = sub.groupby("bin").agg(mean_sim=("mean_sim", "mean"), error=("value", "mean"), sd=("value", "std")).reset_index()
    grp = grp.sort_values("mean_sim")
    ax.errorbar(grp["mean_sim"], grp["error"], yerr=grp["sd"], fmt="o-", capsize=3,
                color="#1f77b4", lw=1.5)
    for _, r in grp.iterrows():
        ax.annotate(str(r["bin"]), (r["mean_sim"], r["error"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7)
    ax.set_xlabel("Mean max Tanimoto similarity to training set")
    ax.set_ylabel(f"{metric} (lower is better)")
    ax.grid(alpha=0.25)


def figS7_to_S12():
    for ds in DS_ORDER:
        is_reg = ds == "caco2_wang"
        main_metric = "RMSE" if is_reg else "Brier"
        if is_reg:
            specs = [("risk", "RMSE", "Risk–coverage: RMSE"), ("bins", "RMSE", "Similarity bins: RMSE")]
        else:
            specs = [("risk", "Brier", "Risk–coverage: Brier"),
                     ("risk", "error_rate", "Risk–coverage: error rate"),
                     ("bins", "Brier", "Similarity bins: Brier")]
        ncol = len(specs)
        fig, axes = plt.subplots(2, ncol, figsize=(5.2 * ncol, 7.8), squeeze=False)
        handles = []
        for r, scheme in enumerate(SCHEME_ORDER):
            for c, (kind, metric, title) in enumerate(specs):
                ax = axes[r, c]
                if kind == "risk":
                    hs = _plot_risk(ax, ds, scheme, metric)
                    if not handles:
                        handles = hs
                else:
                    _plot_bins(ax, ds, scheme, metric)
                ax.set_title(f"{SCHEME_LABEL[scheme]} · {title}", fontsize=9.5)
        fig.legend(handles, ["AD", "Random dropping"], loc="lower center", ncol=2,
                   frameon=False, bbox_to_anchor=(0.5, 0.005))
        fig.suptitle(f"{DS_LABEL[ds]} — applicability-domain diagnostics (mean ± SD; 5 models × 3 seeds)",
                     fontsize=13, y=1.0)
        fig.tight_layout(rect=[0, 0.045, 1, 0.98])
        save(fig, DS_AD_BASE[ds])


def figS13():
    s = pd.read_csv(RES / "seed_variability.csv")
    ratio = s.pivot(index="dataset", columns="model", values="ratio").reindex(index=DS_ORDER, columns=MODEL_ORDER)
    npos = s.pivot(index="dataset", columns="model", values="n_pos_seeds").reindex(index=DS_ORDER, columns=MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(8.1, 5.7))
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=10.0)
    im = ax.imshow(ratio.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
    ax.set_yticks(range(len(DS_ORDER)))
    ax.set_yticklabels([DS_LABEL[d] for d in DS_ORDER])
    for i, ds in enumerate(DS_ORDER):
        for j, model in enumerate(MODEL_ORDER):
            ax.text(j, i, f"{ratio.loc[ds, model]:.2f}\n{int(npos.loc[ds, model])}/3",
                    ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="gap / pooled SD (ratio); annotation: ratio and n_pos_seeds/3")
    ax.set_title("Seed-level stability of the random − scaffold gap (3 seeds)")
    fig.tight_layout()
    save(fig, "figS13_seed_variability")


def figS14():
    fp = pd.read_csv(RES / "tableS_fingerprint_sensitivity.csv")
    col_order = [(scheme, f) for scheme in SCHEME_ORDER for f in ["Morgan", "MACCS", "Combined"]]
    mat = pd.DataFrame(index=DS_ORDER, columns=[f"{s}\n{f}" for s, f in col_order], dtype=float)
    for ds in DS_ORDER:
        for scheme, f in col_order:
            v = fp[(fp.dataset == ds) & (fp.scheme == scheme) & (fp.fp == f)]["relative_diff_pct"]
            mat.loc[ds, f"{scheme}\n{f}"] = float(v.iloc[0])
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    im = ax.imshow(mat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-35, vmax=25, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, fontsize=9)
    ax.set_yticks(range(len(DS_ORDER)))
    ax.set_yticklabels([DS_LABEL[d] for d in DS_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 22 else "black")
    ax.set_title("AD vs random dropping: relative error change by fingerprint (%)\n(negative = AD lower error)")
    fig.colorbar(im, ax=ax, label="Relative difference in mean error (%)")
    fig.tight_layout()
    save(fig, "figS14_fingerprint_sensitivity")


def figS15():
    err = pd.read_csv(RES / "error_summary.csv")
    schemes = ["ALL", "random", "scaffold"]
    labels = {"ALL": "All", "random": "Random", "scaffold": "Scaffold"}
    colors = {"ALL": "#555555", "random": "#1f77b4", "scaffold": "#c0392b"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    # classification high-confidence error rate
    cls = err[err.error_type == "classification_high_conf_wrong"]
    ds_cls = ["bioavailability_ma", "bbb_martins", "clintox", "ames", "cyp3a4_veith"]
    x = np.arange(len(ds_cls))
    w = 0.26
    for k, scheme in enumerate(schemes):
        vals = [float(cls[(cls.dataset == d) & (cls.scheme == scheme)]["high_conf_error_rate"].iloc[0]) * 100 for d in ds_cls]
        axes[0].bar(x + (k - 1) * w, vals, w, label=labels[scheme], color=colors[scheme])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DS_LABEL[d] for d in ds_cls], rotation=20, ha="right")
    axes[0].set_ylabel("High-confidence error rate (%)")
    axes[0].set_title("High-confidence wrong predictions (p≥0.9 & y=0, or p≤0.1 & y=1)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # delta max_sim (flagged minus all), both classification and Caco2 top1% error
    x = np.arange(len(DS_ORDER))
    for k, scheme in enumerate(schemes):
        vals = []
        for d in DS_ORDER:
            row = err[(err.dataset == d) & (err.scheme == scheme)]
            vals.append(float(row["delta_max_sim"].iloc[0]))
        axes[1].bar(x + (k - 1) * w, vals, w, label=labels[scheme], color=colors[scheme])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DS_LABEL[d] for d in DS_ORDER], rotation=20, ha="right")
    axes[1].set_ylabel("Mean max_sim (flagged − all)")
    axes[1].set_title("Similarity of flagged error samples vs all samples")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Error analysis across all datasets and both splits", fontsize=13)
    fig.tight_layout()
    save(fig, "figS15_error_analysis")


def main():
    cal, metrics = build_data()
    for ds in REL_DS_ORDER:
        plot_dataset(ds, cal, metrics)
    figS1_performance()
    figS7_to_S12()
    figS13()
    figS14()
    figS15()
    print("全部补充图 S1–S15 已生成")


if __name__ == "__main__":
    main()
