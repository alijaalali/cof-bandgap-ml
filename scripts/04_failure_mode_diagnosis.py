import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
OUT = BASE / "data" / "processed"

with open(PROC / "feature_alignment_report.json") as f:
    align = json.load(f)
FEATURES = align["numeric_common_features"]

train = pd.read_csv(PROC / "train_core_cof_v5.csv")
ext = pd.read_csv(PROC / "external_test_curatedcof_corecof.csv")

X_train_df = train[FEATURES].astype(float)
X_ext_df = ext[FEATURES].astype(float)

p01 = X_train_df.quantile(0.01)
p99 = X_train_df.quantile(0.99)
X_train_df = X_train_df.clip(lower=p01, upper=p99, axis=1)
X_ext_df = X_ext_df.clip(lower=p01, upper=p99, axis=1)

X_train = X_train_df.values
y_train = train["band_gap_eV"].astype(float).values
X_ext = X_ext_df.values
y_ext = ext["reference_bandgap_eV"].astype(float).values

# ---- refit the two best (least-bad-externally) models for row-level predictions ----
models = {
    "SVR_RBF": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma="scale")),
    "GaussianProcess": make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, random_state=0,
        ),
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
}

ext_preds = {}
for name, est in models.items():
    est.fit(X_train, y_train)
    ext_preds[name] = est.predict(X_ext)

ext_abs_err = {name: np.abs(y_ext - p) for name, p in ext_preds.items()}

# ---- 1. feature-space novelty distance (mean |z-score| vs training mean/std, post-clip) ----
mean = X_train_df.mean()
std = X_train_df.std().replace(0, np.nan)
z_ext = (X_ext_df - mean) / std
novelty = z_ext.abs().mean(axis=1).values  # per-row average |z| across 83 features

novelty_corr = {}
for name, err in ext_abs_err.items():
    rho, p = spearmanr(novelty, err)
    novelty_corr[name] = {"spearman_rho": float(rho), "p_value": float(p)}

# ---- 2. composition-based chemistry proxy: boron-containing vs boron-free ----
b_frac_ext = ext["b_frac"].astype(float).values
is_boron = b_frac_ext > 0
b_frac_train = train["b_frac"].astype(float).values
is_boron_train = b_frac_train > 0

composition_split = {}
for name, err in ext_abs_err.items():
    err_boron = err[is_boron]
    err_noboron = err[~is_boron]
    if len(err_boron) > 1 and len(err_noboron) > 1:
        stat, p = mannwhitneyu(err_boron, err_noboron, alternative="two-sided")
    else:
        stat, p = np.nan, np.nan
    composition_split[name] = {
        "n_boron_containing": int(is_boron.sum()),
        "n_boron_free": int((~is_boron).sum()),
        "mae_boron_containing": float(np.mean(err_boron)) if len(err_boron) else np.nan,
        "mae_boron_free": float(np.mean(err_noboron)) if len(err_noboron) else np.nan,
        "mannwhitney_p": float(p),
    }

# ---- 3. source-level novelty comparison: is CURATED-COF simply further from train in feature space? ----
is_curated = (ext["source_database"] == "CURATED-COF").values
novelty_by_source = {
    "CURATED-COF": {"mean_novelty": float(novelty[is_curated].mean()), "n": int(is_curated.sum())},
    "CoRE-COF_v5_nonoverlap": {"mean_novelty": float(novelty[~is_curated].mean()), "n": int((~is_curated).sum())},
}
stat_src, p_src = mannwhitneyu(novelty[is_curated], novelty[~is_curated], alternative="two-sided")
novelty_by_source["mannwhitney_p_novelty_diff"] = float(p_src)

# cross-check: boron representation by source, and in training
boron_rate = {
    "train_boron_fraction_of_rows": float(is_boron_train.mean()),
    "external_CURATED_boron_fraction": float(is_boron[is_curated].mean()),
    "external_nonoverlap_CoRECOFv5_boron_fraction": float(is_boron[~is_curated].mean()),
}

report = {
    "novelty_distance_vs_error_correlation": novelty_corr,
    "composition_boron_vs_error": composition_split,
    "novelty_by_source": novelty_by_source,
    "boron_representation_rates": boron_rate,
}

with open(OUT / "failure_mode_diagnosis_results.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
