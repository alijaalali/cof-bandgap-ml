import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
MODELS_DIR = BASE / "data" / "processed"
FIGDIR = BASE / "figures_output"
TABDIR = BASE / "tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "font.family": "serif", "pdf.fonttype": 42,
})

C_TRAIN = "#4C72B0"
C_CORE = "#55A868"
C_CURATED = "#DD8452"
C_RAW = "#C44E52"
C_CAL = "#55A868"

with open(PROC / "feature_alignment_report.json") as f:
    align = json.load(f)
FEATURES = align["numeric_common_features"]

train = pd.read_csv(PROC / "train_core_cof_v5.csv")
ext = pd.read_csv(PROC / "external_test_curatedcof_corecof.csv")
with open(MODELS_DIR / "combined_correction_and_chemistry_holdout_results.json") as f:
    phase6 = json.load(f)
with open(MODELS_DIR / "failure_mode_diagnosis_results.json") as f:
    phase3 = json.load(f)

X_train_df = train[FEATURES].astype(float)
X_ext_df = ext[FEATURES].astype(float)
p01, p99 = X_train_df.quantile(0.01), X_train_df.quantile(0.99)
X_train_df_c = X_train_df.clip(lower=p01, upper=p99, axis=1)
X_ext_df_c = X_ext_df.clip(lower=p01, upper=p99, axis=1)
X_train = X_train_df_c.values
y_train = train["band_gap_eV"].astype(float).values
X_ext = X_ext_df_c.values
y_ext = ext["reference_bandgap_eV"].astype(float).values
ext_source = ext["source_database"].values
is_curated = ext_source == "CURATED-COF"


# ===========================================================================
# Figure 8: band-gap label distribution by source (dataset characterization,
# not model performance -- unique info vs. every prior figure).
# ===========================================================================
def figure_8_label_distributions():
    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    bins = np.linspace(0, 5, 26)
    ax.hist(y_train, bins=bins, alpha=0.55, color=C_TRAIN, label=f"Training (CoRE-COF v5.0, n={len(y_train)})", density=True)
    ax.hist(y_ext[~is_curated], bins=bins, alpha=0.55, color=C_CORE,
            label=f"External CoRE-COF v5.0 (n={(~is_curated).sum()})", density=True)
    ax.hist(y_ext[is_curated], bins=bins, alpha=0.55, color=C_CURATED,
            label=f"External CURATED-COF (n={is_curated.sum()})", density=True)
    ax.set_xlabel("Band gap (eV)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure8_label_distributions_by_source.pdf")
    fig.savefig(FIGDIR / "Figure8_label_distributions_by_source.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 9: linkage-chemistry composition of the training set (purely
# descriptive dataset characterization -- unique).
# ===========================================================================
def figure_9_linkage_composition():
    linkage = train["family"].str.split("|").str[0]
    counts = linkage.value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    ax.bar(range(len(counts)), counts.values, color=C_TRAIN)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Number of training structures")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1, str(v), ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure9_linkage_chemistry_composition.pdf")
    fig.savefig(FIGDIR / "Figure9_linkage_chemistry_composition.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 10: per-source SYSTEMATIC BIAS (raw true-pred mean, eV) -- the
# direct evidence for the label-convention-offset finding. Distinct
# from Figure 5, which showed only the post-calibration MAE, not the raw
# bias magnitude that motivated calibration in the first place.
# ===========================================================================
def figure_10_systematic_bias():
    data = phase6["combined_offset_plus_feature_selection"]
    model_names = list(data.keys())
    sources = list(next(iter(data.values()))["full_features"]["per_source_detail"].keys())
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    x = np.arange(len(model_names))
    w = 0.35
    for i, src in enumerate(sources):
        bias = [data[m]["full_features"]["per_source_detail"][src]["bias_eV"] for m in model_names]
        short = src.split(" ")[0]
        ax.bar(x + (i - 0.5) * w, bias, width=w, color=[C_CURATED, C_CORE][i], label=short)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=7.5)
    ax.set_ylabel("Mean bias, true - predicted (eV)")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure10_systematic_bias_by_source.pdf")
    fig.savefig(FIGDIR / "Figure10_systematic_bias_by_source.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 11: feature-space novelty distance vs. absolute error (a
# counter-intuitive negative-correlation finding) -- a scatter never
# plotted before, showing the actual relationship, not just its summary rho.
# ===========================================================================
def figure_11_novelty_vs_error():
    est = HistGradientBoostingRegressor(random_state=0)
    est.fit(X_train, y_train)
    pred = est.predict(X_ext)
    err = np.abs(y_ext - pred)

    mean = X_train_df_c.mean()
    std = X_train_df_c.std().replace(0, np.nan)
    z_ext = (X_ext_df_c - mean) / std
    novelty = z_ext.abs().mean(axis=1).values

    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    ax.scatter(novelty[~is_curated], err[~is_curated], s=10, color=C_CORE, alpha=0.7, label="CoRE-COF v5.0 (new)")
    ax.scatter(novelty[is_curated], err[is_curated], s=10, color=C_CURATED, alpha=0.7, label="CURATED-COF")
    z = np.polyfit(novelty, err, 1)
    xs = np.linspace(novelty.min(), novelty.max(), 50)
    ax.plot(xs, np.polyval(z, xs), color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Feature-space novelty (mean |z| vs. training distribution)")
    ax.set_ylabel("Absolute error, HistGradientBoosting (eV)")
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure11_novelty_vs_error.pdf")
    fig.savefig(FIGDIR / "Figure11_novelty_vs_error.png", dpi=300)
    plt.close(fig)
    return err


# ===========================================================================
# Figure 12: boron-containing vs. boron-free composition, external MAE,
# 3 models -- composition-dependent generalization, a comparison never
# plotted; distinct from the novelty scatter above.
# ===========================================================================
def figure_12_boron_composition():
    models = {
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
        "SVR_RBF": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma="scale")),
        "GaussianProcess": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
                                      normalize_y=True, random_state=0)),
    }
    b_frac = ext["b_frac"].astype(float).values
    is_boron = b_frac > 0

    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    x = np.arange(len(models))
    w = 0.35
    mae_boron, mae_noboron = [], []
    for name, est in models.items():
        est.fit(X_train, y_train)
        pred = est.predict(X_ext)
        err = np.abs(y_ext - pred)
        mae_boron.append(err[is_boron].mean())
        mae_noboron.append(err[~is_boron].mean())
    ax.bar(x - w / 2, mae_boron, width=w, color="#937860", label=f"Boron-containing (n={is_boron.sum()})")
    ax.bar(x + w / 2, mae_noboron, width=w, color="#8C8C8C", label=f"Boron-free (n={(~is_boron).sum()})")
    ax.set_xticks(x)
    ax.set_xticklabels(list(models.keys()), fontsize=7.5)
    ax.set_ylabel("External MAE (eV)")
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure12_boron_composition_MAE.pdf")
    fig.savefig(FIGDIR / "Figure12_boron_composition_MAE.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 13: consensus top-15 feature ranking (actual ranked bar of WHICH
# features matter most, pooled over all 16 models) -- distinct from the
# Figure 7 heatmap, which showed only cross-model AGREEMENT structure, not
# which features are actually most important.
# ===========================================================================
def figure_13_consensus_importance():
    imp_df = pd.read_csv(MODELS_DIR / "permutation_importances_all_models.csv", index_col=0)
    rank_df = imp_df.rank(ascending=False)
    mean_rank = rank_df.mean(axis=1).sort_values().head(15)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    y = np.arange(len(mean_rank))
    ax.barh(y, mean_rank.values[::-1], color=C_TRAIN)
    ax.set_yticks(y)
    ax.set_yticklabels(mean_rank.index[::-1], fontsize=7)
    ax.set_xlabel("Mean rank across 16 models\n(lower = more important)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure13_consensus_feature_ranking.pdf")
    fig.savefig(FIGDIR / "Figure13_consensus_feature_ranking.png", dpi=300)
    plt.close(fig)
    return mean_rank


# ===========================================================================
# Figure 14: residual distribution shape, pre- vs. post-offset-calibration,
# by source -- shows the SHAPE of the error distribution (skew, spread),
# information not present in any single MAE/R2 number reported so far.
# ===========================================================================
def figure_14_residual_distributions(err_histgbm):
    est = HistGradientBoostingRegressor(random_state=0)
    est.fit(X_train, y_train)
    pred = est.predict(X_ext)
    resid_raw = y_ext - pred
    resid_cal = np.copy(resid_raw)
    for s in np.unique(ext_source):
        m = ext_source == s
        bias = np.mean(y_ext[m] - pred[m])
        resid_cal[m] = y_ext[m] - (pred[m] + bias)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    bins = np.linspace(-2.5, 2.5, 26)
    for ax, src, color in zip(axes, [False, True], [C_CORE, C_CURATED]):
        mask = is_curated == src
        ax.hist(resid_raw[mask], bins=bins, alpha=0.5, color=C_RAW, label="Raw", density=True)
        ax.hist(resid_cal[mask], bins=bins, alpha=0.5, color=C_CAL, label="After offset calib.", density=True)
        ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_title("CURATED-COF" if src else "CoRE-COF v5.0 (new)", fontsize=8)
        ax.set_xlabel("Residual, true - predicted (eV)")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure14_residual_distributions_pre_post_calib.pdf")
    fig.savefig(FIGDIR / "Figure14_residual_distributions_pre_post_calib.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# Figure 15: covariate shift in key STRUCTURAL features, train vs. external
# sources (box plots) -- direct visual evidence for the "structural
# features drive the transfer failure" finding, grounded in the raw
# feature values themselves rather than a model-derived R2 number.
# ===========================================================================
def figure_15_structural_covariate_shift():
    feats_to_show = ["volume_per_atom", "density", "n_atoms", "o_frac"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.0))
    groups = [
        ("Train", train[feats_to_show], C_TRAIN),
        ("Ext. CoRE-COF", ext.loc[~is_curated, feats_to_show], C_CORE),
        ("Ext. CURATED", ext.loc[is_curated, feats_to_show], C_CURATED),
    ]
    for i, feat in enumerate(feats_to_show):
        ax = axes[i]
        data = [g[1][feat].astype(float).values for g in groups]
        bp = ax.boxplot(data, tick_labels=[g[0] for g in groups], showfliers=False, patch_artist=True)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(g[2])
            patch.set_alpha(0.6)
        ax.set_title(feat, fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6, rotation=30)
    fig.tight_layout()
    fig.savefig(FIGDIR / "Figure15_structural_covariate_shift.pdf")
    fig.savefig(FIGDIR / "Figure15_structural_covariate_shift.png", dpi=300)
    plt.close(fig)


# ===========================================================================
# New Table: dataset overview (n, label stats, by source) -- descriptive,
# never tabulated before.
# ===========================================================================
def table_dataset_overview():
    rows = []
    for label, y in [
        ("Training (CoRE-COF v5.0)", y_train),
        ("External: CoRE-COF v5.0 (non-overlapping)", y_ext[~is_curated]),
        ("External: CURATED-COF", y_ext[is_curated]),
    ]:
        rows.append({
            "Set": label, "n": len(y), "Mean (eV)": round(float(np.mean(y)), 3),
            "SD (eV)": round(float(np.std(y, ddof=1)), 3), "Min (eV)": round(float(np.min(y)), 3),
            "Max (eV)": round(float(np.max(y)), 3),
        })
    pd.DataFrame(rows).to_csv(TABDIR / "Table0_dataset_overview.csv", index=False)


def table_consensus_importance(mean_rank):
    df = mean_rank.reset_index()
    df.columns = ["Feature", "Mean rank across 16 models"]
    df.to_csv(TABDIR / "TableS7_consensus_feature_ranking_top15.csv", index=False)


if __name__ == "__main__":
    figure_8_label_distributions()
    figure_9_linkage_composition()
    figure_10_systematic_bias()
    err = figure_11_novelty_vs_error()
    figure_12_boron_composition()
    mean_rank = figure_13_consensus_importance()
    figure_14_residual_distributions(err)
    figure_15_structural_covariate_shift()
    table_dataset_overview()
    table_consensus_importance(mean_rank)
    print("Done. New figures 8-15 and Table0/TableS7 written.")
