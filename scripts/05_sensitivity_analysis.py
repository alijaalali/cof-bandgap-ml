import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
OUT = BASE / "data" / "processed"

RNG = np.random.RandomState(20261207)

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
X_ext = X_ext_df.values
y_ext = ext["reference_bandgap_eV"].astype(float).values
ext_source = ext["source_database"].values
ext_cof_name = ext["cof_name"].values
ext_filename = ext["filename"].values

MODELS = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=0),
    "Lasso": Lasso(alpha=0.01, random_state=0, max_iter=20000),
    "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=0, max_iter=20000),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "SVR_RBF": SVR(kernel="rbf", C=10.0, gamma="scale"),
    "DecisionTree": DecisionTreeRegressor(max_depth=6, random_state=0),
    "RandomForest": RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1),
    "GradientBoosting": GradientBoostingRegressor(random_state=0),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0),
    "AdaBoost": AdaBoostRegressor(random_state=0, n_estimators=200),
    "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0, verbosity=0, n_jobs=-1),
    "LightGBM": lgb.LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0, verbosity=-1, n_jobs=-1),
    "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=0),
    "GaussianProcess": GaussianProcessRegressor(
        kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1), normalize_y=True, random_state=0,
    ),
}
NEEDS_SCALING = {"LinearRegression", "Ridge", "Lasso", "ElasticNet", "KNN", "SVR_RBF", "MLP", "GaussianProcess"}


def build_estimator(name):
    model = MODELS[name]
    return make_pipeline(StandardScaler(), model) if name in NEEDS_SCALING else model


# ---- 1. Residual concentration check (post per-source offset calibration) ----
rep_models = ["SVR_RBF", "GaussianProcess", "HistGradientBoosting"]
concentration_report = {}
for name in rep_models:
    est = build_estimator(name)
    est.fit(X_train, y_train)
    pred = est.predict(X_ext)
    out_rows = []
    for s in np.unique(ext_source):
        mask = ext_source == s
        bias = np.mean(y_ext[mask] - pred[mask])
        resid = np.abs(y_ext[mask] - (pred[mask] + bias))
        sq = resid ** 2
        order = np.argsort(-sq)
        total_sq = sq.sum()
        top10pct_n = max(1, int(round(0.10 * mask.sum())))
        top10_share = sq[order][:top10pct_n].sum() / total_sq if total_sq > 0 else np.nan
        names = ext_cof_name[mask][order][:10]
        fnames = ext_filename[mask][order][:10]
        worst_resid = resid[order][:10]
        out_rows.append({
            "source": s, "n": int(mask.sum()),
            "top10pct_n_rows": top10pct_n,
            "top10pct_share_of_total_sq_error": float(top10_share),
            "worst_10_entries": [
                {"cof_name": str(n), "filename": str(fn), "abs_residual_after_calib_eV": float(r)}
                for n, fn, r in zip(names, fnames, worst_resid)
            ],
        })
    concentration_report[name] = out_rows

# ---- 2. Cross-model permutation-importance agreement (uniform method for ALL 16 models) ----
perm_importance_matrix = {}
for name in MODELS:
    est = build_estimator(name)
    est.fit(X_train, y_train)
    r = permutation_importance(est, X_ext, y_ext, n_repeats=20, random_state=0, scoring="r2", n_jobs=-1)
    perm_importance_matrix[name] = dict(zip(FEATURES, r.importances_mean.tolist()))

imp_df = pd.DataFrame(perm_importance_matrix)
rank_df = imp_df.rank(ascending=False)
spearman_corr = rank_df.corr(method="spearman")
top10_sets = {name: set(imp_df[name].sort_values(ascending=False).head(10).index) for name in imp_df.columns}
names_list = list(top10_sets.keys())
top10_overlap = {}
for i in range(len(names_list)):
    for j in range(i + 1, len(names_list)):
        a, b = names_list[i], names_list[j]
        top10_overlap[f"{a}__{b}"] = len(top10_sets[a] & top10_sets[b])

mean_rank_across_models = rank_df.mean(axis=1).sort_values()
consensus_top10 = mean_rank_across_models.head(10).to_dict()

# ---- 3. Feature-group ablation (HistGradientBoosting + SVR_RBF) ----
_STRUCTURAL_CANDIDATES = [
    "density", "volume", "n_atoms", "layered", "stack_len", "n_pbc_bonds_cut",
    "n_unique_fragments", "volume_per_atom", "pbc_bond_per_atom",
    "packing_inverse_volume_per_atom", "lattice_min_A", "lattice_mid_A",
    "lattice_max_A", "lattice_anisotropy", "lattice_aspect_mid_min", "alpha_deg",
    "beta_deg", "gamma_deg", "angle_deviation_deg", "n_frac", "b_frac", "o_frac",
    "hetero_frac",
]
# Only keep candidates that actually survived the train/external numeric-
# intersection in 02_feature_alignment_check.py (e.g. "stack_len" did not).
STRUCTURAL = [c for c in _STRUCTURAL_CANDIDATES if c in FEATURES]
NODE_ELECTRONIC = [c for c in FEATURES if c.startswith("node_") and not c.startswith("nodelinker_")]
LINKER_ELECTRONIC = [c for c in FEATURES if c.startswith("linker_")]
INTERACTION = [c for c in FEATURES if c not in STRUCTURAL and c not in NODE_ELECTRONIC and c not in LINKER_ELECTRONIC]

GROUPS = {
    "structural_only": STRUCTURAL,
    "node_electronic_only": NODE_ELECTRONIC,
    "linker_electronic_only": LINKER_ELECTRONIC,
    "interaction_only": INTERACTION,
    "full_feature_set": FEATURES,
}


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def grouped_cv_r2(name, cols):
    idx = [FEATURES.index(c) for c in cols]
    gkf = GroupKFold(n_splits=5)
    oof = np.full_like(y_train, fill_value=np.nan, dtype=float)
    for tr_idx, te_idx in gkf.split(X_train, y_train, groups):
        est = build_estimator(name)
        est.fit(X_train[tr_idx][:, idx], y_train[tr_idx])
        oof[te_idx] = est.predict(X_train[te_idx][:, idx])
    return r2(y_train, oof)


ablation_report = {}
for model_name in ["HistGradientBoosting", "SVR_RBF"]:
    ablation_report[model_name] = {}
    for gname, cols in GROUPS.items():
        if len(cols) == 0:
            continue
        idx = [FEATURES.index(c) for c in cols]
        in_dist_r2 = grouped_cv_r2(model_name, cols)
        est_full = build_estimator(model_name)
        est_full.fit(X_train[:, idx], y_train)
        ext_pred = est_full.predict(X_ext[:, idx])
        ext_r2 = r2(y_ext, ext_pred)
        ablation_report[model_name][gname] = {
            "n_features": len(cols), "in_distribution_grouped_cv_R2": float(in_dist_r2),
            "external_extrapolation_R2": float(ext_r2),
        }

final_report = {
    "residual_concentration_post_offset_calibration": concentration_report,
    "permutation_importance_spearman_corr_across_16_models": spearman_corr.round(3).to_dict(),
    "permutation_importance_top10_pairwise_overlap": top10_overlap,
    "consensus_top10_features_by_mean_rank": consensus_top10,
    "feature_group_ablation": ablation_report,
    "feature_group_membership": {k: v for k, v in GROUPS.items() if k != "full_feature_set"},
}

with open(OUT / "sensitivity_analysis_results.json", "w") as f:
    json.dump(final_report, f, indent=2)

imp_df.to_csv(OUT / "permutation_importances_all_models.csv")

print(json.dumps({
    "consensus_top10_features_by_mean_rank": consensus_top10,
    "feature_group_ablation": ablation_report,
}, indent=2))
print("\nResidual concentration (top-10%-of-rows share of total squared error):")
for name, rows in concentration_report.items():
    for row in rows:
        print(f"  {name} / {row['source']}: top10%-rows share={row['top10pct_share_of_total_sq_error']:.3f}")
