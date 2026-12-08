import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.model_selection import GroupKFold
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
groups = train["family"].values
linkage = train["family"].str.split("|").str[0].values

X_ext = X_ext_df.values
y_ext = ext["reference_bandgap_eV"].astype(float).values
ext_source = ext["source_database"].values

STRUCTURAL = [c for c in [
    "density", "volume", "n_atoms", "layered", "n_pbc_bonds_cut",
    "n_unique_fragments", "volume_per_atom", "pbc_bond_per_atom",
    "packing_inverse_volume_per_atom", "lattice_min_A", "lattice_mid_A",
    "lattice_max_A", "lattice_anisotropy", "lattice_aspect_mid_min", "alpha_deg",
    "beta_deg", "gamma_deg", "angle_deviation_deg", "n_frac", "b_frac", "o_frac",
    "hetero_frac",
] if c in FEATURES]
ELECTRONIC_PLUS_INTERACTION = [c for c in FEATURES if c not in STRUCTURAL]

MODELS = {
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
    "SVR_RBF": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, gamma="scale")),
    "GaussianProcess": make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
                                  normalize_y=True, random_state=0),
    ),
}


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


# ---- Part A: combined "electronic-only features + per-source offset calibration" ----
combined_report = {}
idx_elec = [FEATURES.index(c) for c in ELECTRONIC_PLUS_INTERACTION]
idx_full = list(range(len(FEATURES)))
for name, model in MODELS.items():
    row = {}
    for feat_label, idx in [("full_features", idx_full), ("electronic_plus_interaction_only", idx_elec)]:
        est = model
        est.fit(X_train[:, idx], y_train)
        pred = est.predict(X_ext[:, idx])
        raw_r2 = r2(y_ext, pred)
        raw_mae = mae(y_ext, pred)
        per_source = {}
        all_calibrated_pred = np.copy(pred)
        for s in np.unique(ext_source):
            m = ext_source == s
            bias = np.mean(y_ext[m] - pred[m])
            all_calibrated_pred[m] = pred[m] + bias
            per_source[s] = {"bias_eV": float(bias), "r2_after": float(r2(y_ext[m], pred[m] + bias)),
                              "mae_after": mae(y_ext[m], pred[m] + bias)}
        row[feat_label] = {
            "raw_external_R2": float(raw_r2), "raw_external_MAE": raw_mae,
            "after_per_source_offset_R2_pooled": float(r2(y_ext, all_calibrated_pred)),
            "after_per_source_offset_MAE_pooled": mae(y_ext, all_calibrated_pred),
            "per_source_detail": per_source,
        }
    combined_report[name] = row

# ---- Part B: leave-one-linkage-chemistry-out, full vs electronic-only features ----
unique_linkages, counts = np.unique(linkage, return_counts=True)
eligible = unique_linkages[counts >= 5]  # standing small-n honesty: report but flag thinner ones separately
all_linkages_detail = dict(zip(unique_linkages.tolist(), counts.tolist()))

loo_report = {"linkage_counts": all_linkages_detail, "eligible_min_n5": eligible.tolist(), "results": {}}
for name, model in MODELS.items():
    loo_report["results"][name] = {}
    for feat_label, idx in [("full_features", idx_full), ("electronic_plus_interaction_only", idx_elec)]:
        per_linkage = {}
        for link in unique_linkages:
            mask_test = linkage == link
            mask_train = ~mask_test
            n_test = int(mask_test.sum())
            if n_test < 2:
                continue
            est = model
            est.fit(X_train[mask_train][:, idx], y_train[mask_train])
            pred = est.predict(X_train[mask_test][:, idx])
            per_linkage[link] = {
                "n_held_out": n_test,
                "R2": float(r2(y_train[mask_test], pred)),
                "MAE": mae(y_train[mask_test], pred),
                "thin_n_lt_5": bool(n_test < 5),
            }
        loo_report["results"][name][feat_label] = per_linkage

final = {"combined_offset_plus_feature_selection": combined_report, "leave_one_linkage_out": loo_report}
with open(OUT / "combined_correction_and_chemistry_holdout_results.json", "w") as f:
    json.dump(final, f, indent=2)

print(json.dumps(final, indent=2))
