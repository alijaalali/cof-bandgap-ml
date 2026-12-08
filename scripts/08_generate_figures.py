import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
MODELS_DIR = BASE / "data" / "processed"
FIGDIR = BASE / "figures_output"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "font.family": "serif", "pdf.fonttype": 42,
})

COLOR_INDIST = "#4C72B0"
COLOR_EXT = "#C44E52"
COLOR_CURATED = "#DD8452"
COLOR_CORECOF = "#55A868"
COLOR_FULL = "#4C72B0"
COLOR_ELEC = "#8172B2"
COLOR_RAW = "#C44E52"
COLOR_CALIB = "#55A868"

with open(MODELS_DIR / "benchmark_results.json") as f:
    bench = json.load(f)
with open(MODELS_DIR / "sensitivity_analysis_results.json") as f:
    phase5 = json.load(f)
with open(MODELS_DIR / "combined_correction_and_chemistry_holdout_results.json") as f:
    phase6 = json.load(f)
with open(PROC / "feature_alignment_report.json") as f:
    align = json.load(f)
FEATURES = align["numeric_common_features"]

train = pd.read_csv(PROC / "train_core_cof_v5.csv")
ext = pd.read_csv(PROC / "external_test_curatedcof_corecof.csv")

MODEL_ORDER = list(bench["model_results"].keys())


# ===========================================================================
# Figure 1 (main): in-distribution vs external R2, all 16 models, with 95% CI
# ===========================================================================
def figure_1_model_comparison():
    ind_r2 = [bench["model_results"][m]["in_distribution_grouped_cv"]["R2"] for m in MODEL_ORDER]
    ind_ci = [bench["model_results"][m]["in_distribution_grouped_cv_CI95"]["R2"] for m in MODEL_ORDER]
    order = np.argsort(ind_r2)[::-1]
    models_sorted = [MODEL_ORDER[i] for i in order]
    ind_sorted = [ind_r2[i] for i in order]
    ind_err = np.array([[ind_sorted[k] - ind_ci[order[k]][0], ind_ci[order[k]][1] - ind_sorted[k]]
                         for k in range(len(order))]).T

    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    y = np.arange(len(models_sorted))
    ax.errorbar(ind_sorted, y, xerr=ind_err, fmt="o", color=COLOR_INDIST, markersize=4, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(models_sorted, fontsize=7)
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_xlabel(r"$R^2$")
    ax.set_title("In-distribution (family-grouped 5-fold CV)", fontsize=8)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure1_indist_model_comparison.pdf")
    fig.savefig(FIGDIR / "Figure1_indist_model_comparison.png", dpi=300)
    plt.close(fig)


def figure_1b_external_model_comparison():
    ext_r2 = [bench["model_results"][m]["external_extrapolation"]["R2"] for m in MODEL_ORDER]
    ext_ci = [bench["model_results"][m]["external_extrapolation_CI95"]["R2"] for m in MODEL_ORDER]
    order = np.argsort(ext_r2)[::-1]
    models_sorted = [MODEL_ORDER[i] for i in order]
    ext_sorted = [ext_r2[i] for i in order]
    ext_err = np.array([[ext_sorted[k] - ext_ci[order[k]][0], ext_ci[order[k]][1] - ext_sorted[k]]
                         for k in range(len(order))]).T

    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    y = np.arange(len(models_sorted))
    ax.errorbar(ext_sorted, y, xerr=ext_err, fmt="s", color=COLOR_EXT, markersize=4, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(models_sorted, fontsize=7)
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_xlabel(r"$R^2$")
    ax.set_title("External extrapolation\n(CoRE-COF v5.0 + CURATED-COF)", fontsize=8)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure2_external_model_comparison.pdf")
    fig.savefig(FIGDIR / "Figure2_external_model_comparison.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 3 (main): parity plots, best model, in-distribution OOF vs external
# ===========================================================================
def figure_3_parity():
    import warnings
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    X_train_df = train[FEATURES].astype(float)
    X_ext_df = ext[FEATURES].astype(float)
    p01, p99 = X_train_df.quantile(0.01), X_train_df.quantile(0.99)
    X_train_df = X_train_df.clip(lower=p01, upper=p99, axis=1)
    X_ext_df = X_ext_df.clip(lower=p01, upper=p99, axis=1)
    X_train = X_train_df.values
    y_train = train["band_gap_eV"].astype(float).values
    groups = train["family"].values
    X_ext = X_ext_df.values
    y_ext = ext["reference_bandgap_eV"].astype(float).values
    ext_source = ext["source_database"].values

    gkf = GroupKFold(n_splits=5)
    oof = np.full_like(y_train, np.nan, dtype=float)
    for tr, te in gkf.split(X_train, y_train, groups):
        m = HistGradientBoostingRegressor(random_state=0)
        m.fit(X_train[tr], y_train[tr])
        oof[te] = m.predict(X_train[te])

    m_full = HistGradientBoostingRegressor(random_state=0)
    m_full.fit(X_train, y_train)
    ext_pred = m_full.predict(X_ext)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
    ax = axes[0]
    ax.scatter(y_train, oof, s=10, color=COLOR_INDIST, alpha=0.7, edgecolor="none")
    lims = [min(y_train.min(), oof.min()) - 0.1, max(y_train.max(), oof.max()) + 0.1]
    ax.plot(lims, lims, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Reference band gap (eV)")
    ax.set_ylabel("Predicted band gap (eV)")
    ax.set_title("In-distribution (OOF, grouped 5-fold)", fontsize=8)

    ax2 = axes[1]
    is_curated = ext_source == "CURATED-COF"
    ax2.scatter(y_ext[~is_curated], ext_pred[~is_curated], s=10, color=COLOR_CORECOF,
                alpha=0.7, edgecolor="none", label="CoRE-COF v5.0 (new)")
    ax2.scatter(y_ext[is_curated], ext_pred[is_curated], s=10, color=COLOR_CURATED,
                alpha=0.7, edgecolor="none", label="CURATED-COF")
    lims2 = [min(y_ext.min(), ext_pred.min()) - 0.1, max(y_ext.max(), ext_pred.max()) + 0.1]
    ax2.plot(lims2, lims2, color="gray", linewidth=0.8, linestyle="--")
    ax2.set_xlim(lims2); ax2.set_ylim(lims2)
    ax2.set_xlabel("Reference band gap (eV)")
    ax2.set_ylabel("Predicted band gap (eV)")
    ax2.set_title("External extrapolation", fontsize=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure3_parity_HistGradientBoosting.pdf")
    fig.savefig(FIGDIR / "Figure3_parity_HistGradientBoosting.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 4 (SI): feature-group ablation bar chart
# ===========================================================================
def figure_4_feature_group_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, model_name in zip(axes, ["HistGradientBoosting", "SVR_RBF"]):
        groups_data = phase5["feature_group_ablation"][model_name]
        gnames = list(groups_data.keys())
        labels = [g.replace("_", " ") for g in gnames]
        ind = [groups_data[g]["in_distribution_grouped_cv_R2"] for g in gnames]
        extv = [groups_data[g]["external_extrapolation_R2"] for g in gnames]
        x = np.arange(len(gnames))
        w = 0.35
        ax.bar(x - w / 2, ind, width=w, color=COLOR_INDIST, label="In-distribution")
        ax.bar(x + w / 2, extv, width=w, color=COLOR_EXT, label="External")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=6.5)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.set_title(model_name, fontsize=8)
    axes[0].set_ylabel(r"$R^2$")
    axes[0].legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure4_feature_group_ablation.pdf")
    fig.savefig(FIGDIR / "Figure4_feature_group_ablation.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 5 (SI): offset calibration before/after, per source, 3 models
# ===========================================================================
def figure_5_offset_calibration():
    data = phase6["combined_offset_plus_feature_selection"]
    model_names = list(data.keys())
    sources = list(next(iter(data.values()))["full_features"]["per_source_detail"].keys())
    short_src = {sources[0]: sources[0].split(" ")[0], sources[1]: sources[1].split(" ")[0]}

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    x = np.arange(len(model_names))
    w = 0.18
    for i, src in enumerate(sources):
        raw_mae = []
        after_mae = []
        for m in model_names:
            d = data[m]["full_features"]
            after_mae.append(d["per_source_detail"][src]["mae_after"])
        ax.bar(x + (i - 0.5) * w * 2, after_mae, width=w,
               color=[COLOR_CURATED, COLOR_CORECOF][i], label=f"{short_src[src]} (after offset)")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=7)
    ax.set_ylabel("MAE after per-source offset calibration (eV)")
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure5_offset_calibration_MAE.pdf")
    fig.savefig(FIGDIR / "Figure5_offset_calibration_MAE.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 6 (SI): leave-one-linkage-chemistry-out, full vs electronic-only
# ===========================================================================
def figure_6_leave_one_linkage_out():
    loo = phase6["leave_one_linkage_out"]
    model_name = "HistGradientBoosting"
    full = loo["results"][model_name]["full_features"]
    elec = loo["results"][model_name]["electronic_plus_interaction_only"]
    linkages = list(full.keys())
    linkages_sorted = sorted(linkages, key=lambda k: -full[k]["n_held_out"])

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    x = np.arange(len(linkages_sorted))
    w = 0.35
    full_r2 = [full[k]["R2"] for k in linkages_sorted]
    elec_r2 = [elec[k]["R2"] for k in linkages_sorted]
    thin = [full[k]["thin_n_lt_5"] for k in linkages_sorted]
    ax.bar(x - w / 2, full_r2, width=w, color=COLOR_FULL, label="Full feature set")
    ax.bar(x + w / 2, elec_r2, width=w, color=COLOR_ELEC, label="Electronic + interaction only")
    labels = [f"{k}{'*' if t else ''} (n={full[k]['n_held_out']})" for k, t in zip(linkages_sorted, thin)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_ylabel(r"$R^2$ (held-out linkage chemistry)")
    ax.set_title(f"{model_name}: leave-one-linkage-chemistry-out (* = n<5, thin)", fontsize=7.5)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure6_leave_one_linkage_out.pdf")
    fig.savefig(FIGDIR / "Figure6_leave_one_linkage_out.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 7 (SI): cross-model permutation-importance Spearman correlation heatmap
# ===========================================================================
def figure_7_importance_heatmap():
    corr = pd.DataFrame(phase5["permutation_importance_spearman_corr_across_16_models"])
    models_ = list(corr.columns)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(models_)))
    ax.set_yticks(range(len(models_)))
    ax.set_xticklabels(models_, rotation=90, fontsize=6)
    ax.set_yticklabels(models_, fontsize=6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman rank correlation\n(feature-importance agreement)", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure7_importance_agreement_heatmap.pdf")
    fig.savefig(FIGDIR / "Figure7_importance_agreement_heatmap.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure_1_model_comparison()
    figure_1b_external_model_comparison()
    figure_3_parity()
    figure_4_feature_group_ablation()
    figure_5_offset_calibration()
    figure_6_leave_one_linkage_out()
    figure_7_importance_heatmap()
    print("Figures written to", FIGDIR)
    for f in sorted(FIGDIR.glob("*.png")):
        print(" ", f.name)
