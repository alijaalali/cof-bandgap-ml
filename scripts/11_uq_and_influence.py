import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data/processed"
SEED = 0

with open(PROC / "feature_alignment_report.json") as f:
    align = json.load(f)
FEATURES = align["numeric_common_features"]

train = pd.read_csv(PROC / "train_core_cof_v5.csv")
ext = pd.read_csv(PROC / "external_test_curatedcof_corecof.csv")

X_train_df = train[FEATURES].astype(float)
X_ext_df = ext[FEATURES].astype(float)
p01, p99 = X_train_df.quantile(0.01), X_train_df.quantile(0.99)
X_train_df = X_train_df.clip(lower=p01, upper=p99, axis=1)
X_ext_df = X_ext_df.clip(lower=p01, upper=p99, axis=1)

X_train = X_train_df.values
y_train = train["band_gap_eV"].astype(float).values
X_ext = X_ext_df.values
y_ext = ext["reference_bandgap_eV"].astype(float).values

print(f"Train: {len(X_train)} rows, External: {len(X_ext)} rows, {len(FEATURES)} features")

# ---------------------------------------------------------------------------
# 1. Uncertainty-quantification calibration (RandomForest tree-spread)
# ---------------------------------------------------------------------------

rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
rf.fit(X_train, y_train)

tree_preds = np.stack([t.predict(X_ext) for t in rf.estimators_], axis=0)
pred_ext = tree_preds.mean(axis=0)
uncertainty_ext = tree_preds.std(axis=0)
abs_err_ext = np.abs(y_ext - pred_ext)

rho, pval = spearmanr(uncertainty_ext, abs_err_ext)
print(f"Spearman(uncertainty, |error|) on external set: rho={rho:.3f}, p={pval:.2e}")

order = np.argsort(-uncertainty_ext)
n = len(order)
deciles = []
for d in range(10):
    idx = order[int(d * n / 10):int((d + 1) * n / 10)]
    deciles.append(dict(decile_most_to_least_uncertain=d,
                         mean_uncertainty=float(uncertainty_ext[idx].mean()),
                         mean_abs_error=float(abs_err_ext[idx].mean())))
for row in deciles:
    print(f"  decile {row['decile_most_to_least_uncertain']}: "
          f"mean_unc={row['mean_uncertainty']:.4f}  mean_|err|={row['mean_abs_error']:.4f}")

frac_discard = 0.30
n_keep = int(np.ceil((1 - frac_discard) * n))
keep_idx = order[-n_keep:]
mae_all = mean_absolute_error(y_ext, pred_ext)
mae_retained = mean_absolute_error(y_ext[keep_idx], pred_ext[keep_idx])
r2_all = r2_score(y_ext, pred_ext)
r2_retained = r2_score(y_ext[keep_idx], pred_ext[keep_idx])

uq_summary = dict(
    spearman_rho=float(rho), spearman_p=float(pval),
    mae_all=float(mae_all), mae_retained_after_discarding_30pct_most_uncertain=float(mae_retained),
    r2_all=float(r2_all), r2_retained_after_discarding_30pct_most_uncertain=float(r2_retained),
    deciles=deciles,
)
print(f"\nMAE all={mae_all:.3f}, retained (discard 30% most uncertain)={mae_retained:.3f}")
print(f"R2 all={r2_all:.3f}, retained={r2_retained:.3f}")

# ---------------------------------------------------------------------------
# 2. Training-data leverage/influence cleaning
# ---------------------------------------------------------------------------

n_components = min(10, X_train.shape[1] - 1, X_train.shape[0] - 2)
pca = PCA(n_components=n_components, random_state=SEED)
Z = pca.fit_transform(X_train)
lin = LinearRegression().fit(Z, y_train)
resid = y_train - lin.predict(Z)
n_tr, p = Z.shape[0], Z.shape[1] + 1
Zd = np.column_stack([np.ones(n_tr), Z])
XtX_inv = np.linalg.pinv(Zd.T @ Zd)
h = np.einsum("ij,jk,ik->i", Zd, XtX_inv, Zd)
h = np.clip(h, 1e-12, 1 - 1e-12)
mse = np.sum(resid ** 2) / (n_tr - p)
cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)

n_flag = max(1, int(np.ceil(0.01 * n_tr)))
flagged_idx = np.argsort(cooks_d)[::-1][:n_flag]
flagged_names = train.iloc[flagged_idx]["COF"].tolist() if "COF" in train.columns else flagged_idx.tolist()

model_with = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
model_with.fit(X_train, y_train)
pred_ext_with = model_with.predict(X_ext)
mae_with = mean_absolute_error(y_ext, pred_ext_with)
r2_with = r2_score(y_ext, pred_ext_with)

keep_mask = np.ones(n_tr, dtype=bool)
keep_mask[flagged_idx] = False
model_without = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=8)
model_without.fit(X_train[keep_mask], y_train[keep_mask])
pred_ext_without = model_without.predict(X_ext)
mae_without = mean_absolute_error(y_ext, pred_ext_without)
r2_without = r2_score(y_ext, pred_ext_without)

influence_summary = dict(
    n_train=int(n_tr), n_flagged_top1pct=int(n_flag), flagged_names=flagged_names,
    mae_external_with_flagged=float(mae_with), r2_external_with_flagged=float(r2_with),
    mae_external_without_flagged=float(mae_without), r2_external_without_flagged=float(r2_without),
)
print("\nInfluence-cleaning result (external collapse persists?):")
for k, v in influence_summary.items():
    print(f"  {k}: {v}")

out = dict(uq_calibration=uq_summary, influence_cleaning=influence_summary)
out_path = PROC / "uq_and_influence_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWritten: {out_path}")
