import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "data" / "processed"
TABLES_DIR = BASE / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

METRIC_ORDER = ["MAE", "RMSE", "R2", "MAPE", "SMAPE", "MSLE", "MASE", "MAD"]

with open(MODELS_DIR / "benchmark_results.json") as f:
    bench = json.load(f)
with open(MODELS_DIR / "sensitivity_analysis_results.json") as f:
    phase5 = json.load(f)
with open(MODELS_DIR / "combined_correction_and_chemistry_holdout_results.json") as f:
    phase6 = json.load(f)

MODEL_ORDER = list(bench["model_results"].keys())

# ---------------------------------------------------------------------------
# Table 1 (main text): compact R2/MAE comparison, all 16 models, both
# conditions, with 95% bootstrap CI on R2.
# ---------------------------------------------------------------------------
rows = []
for name in MODEL_ORDER:
    r = bench["model_results"][name]
    ind = r["in_distribution_grouped_cv"]
    ext = r["external_extrapolation"]
    ind_ci = r["in_distribution_grouped_cv_CI95"]["R2"]
    ext_ci = r["external_extrapolation_CI95"]["R2"]
    rows.append({
        "Model": name,
        "In-dist R2": round(ind["R2"], 3),
        "In-dist R2 95% CI": f"[{ind_ci[0]:.3f}, {ind_ci[1]:.3f}]",
        "In-dist MAE (eV)": round(ind["MAE"], 3),
        "External R2": round(ext["R2"], 3),
        "External R2 95% CI": f"[{ext_ci[0]:.3f}, {ext_ci[1]:.3f}]",
        "External MAE (eV)": round(ext["MAE"], 3),
    })
table1 = pd.DataFrame(rows).sort_values("In-dist R2", ascending=False)
table1.to_csv(TABLES_DIR / "Table1_main_model_comparison.csv", index=False)

# ---------------------------------------------------------------------------
# Table S1 (SI): full extended 8-metric reference table, both conditions,
# all 16 models -- the complete metric set per the 2026-12-06 standing rule.
# ---------------------------------------------------------------------------
s1_rows = []
for name in MODEL_ORDER:
    r = bench["model_results"][name]
    row = {"Model": name, "Condition": "In-distribution (grouped 5-fold CV)"}
    row.update({m: round(r["in_distribution_grouped_cv"][m], 4) for m in METRIC_ORDER})
    s1_rows.append(row)
    row2 = {"Model": name, "Condition": "External extrapolation (pooled)"}
    row2.update({m: round(r["external_extrapolation"][m], 4) for m in METRIC_ORDER})
    s1_rows.append(row2)
table_s1 = pd.DataFrame(s1_rows)
table_s1.to_csv(TABLES_DIR / "TableS1_full_extended_metrics_all_models.csv", index=False)

# ---------------------------------------------------------------------------
# Table S2 (SI): per-source external breakdown, full 8-metric set, all models.
# ---------------------------------------------------------------------------
s2_rows = []
for name in MODEL_ORDER:
    by_src = bench["model_results"][name]["external_by_source"]
    for src, m in by_src.items():
        row = {"Model": name, "External source": src}
        row.update({k: round(m[k], 4) for k in METRIC_ORDER})
        s2_rows.append(row)
table_s2 = pd.DataFrame(s2_rows)
table_s2.to_csv(TABLES_DIR / "TableS2_per_source_external_breakdown.csv", index=False)

# ---------------------------------------------------------------------------
# Table S3 (SI): feature-group ablation.
# ---------------------------------------------------------------------------
s3_rows = []
for model_name, groups in phase5["feature_group_ablation"].items():
    for gname, m in groups.items():
        s3_rows.append({
            "Model": model_name, "Feature group": gname, "N features": m["n_features"],
            "In-dist R2": round(m["in_distribution_grouped_cv_R2"], 3),
            "External R2": round(m["external_extrapolation_R2"], 3),
        })
table_s3 = pd.DataFrame(s3_rows)
table_s3.to_csv(TABLES_DIR / "TableS3_feature_group_ablation.csv", index=False)

# ---------------------------------------------------------------------------
# Table S4 (SI): per-source offset calibration, before/after, full+electronic.
# ---------------------------------------------------------------------------
s4_rows = []
for model_name, feats in phase6["combined_offset_plus_feature_selection"].items():
    for feat_label, m in feats.items():
        s4_rows.append({
            "Model": model_name, "Feature set": feat_label,
            "Raw external R2": round(m["raw_external_R2"], 3),
            "Raw external MAE (eV)": round(m["raw_external_MAE"], 3),
            "After offset R2 (pooled)": round(m["after_per_source_offset_R2_pooled"], 3),
            "After offset MAE (eV, pooled)": round(m["after_per_source_offset_MAE_pooled"], 3),
        })
        for src, d in m["per_source_detail"].items():
            s4_rows[-1][f"Bias_{src.split(' ')[0]} (eV)"] = round(d["bias_eV"], 3)
table_s4 = pd.DataFrame(s4_rows)
table_s4.to_csv(TABLES_DIR / "TableS4_offset_calibration.csv", index=False)

# ---------------------------------------------------------------------------
# Table S5 (SI): leave-one-linkage-chemistry-out.
# ---------------------------------------------------------------------------
loo = phase6["leave_one_linkage_out"]
s5_rows = []
for model_name, feats in loo["results"].items():
    for feat_label, linkages in feats.items():
        for link, m in linkages.items():
            s5_rows.append({
                "Model": model_name, "Feature set": feat_label, "Held-out linkage": link,
                "N held out": m["n_held_out"], "R2": round(m["R2"], 3), "MAE (eV)": round(m["MAE"], 3),
                "Thin (n<5)": m["thin_n_lt_5"],
            })
table_s5 = pd.DataFrame(s5_rows)
table_s5.to_csv(TABLES_DIR / "TableS5_leave_one_linkage_out.csv", index=False)

# ---------------------------------------------------------------------------
# Table S6 (SI): residual concentration (post-calibration).
# ---------------------------------------------------------------------------
s6_rows = []
for model_name, rows_ in phase5["residual_concentration_post_offset_calibration"].items():
    for row in rows_:
        s6_rows.append({
            "Model": model_name, "Source": row["source"], "N": row["n"],
            "Top-10%-rows share of total squared error": round(row["top10pct_share_of_total_sq_error"], 3),
        })
table_s6 = pd.DataFrame(s6_rows)
table_s6.to_csv(TABLES_DIR / "TableS6_residual_concentration.csv", index=False)

print("Tables written to", TABLES_DIR)
for f in sorted(TABLES_DIR.glob("*.csv")):
    df = pd.read_csv(f)
    print(f"  {f.name}: {df.shape[0]} rows x {df.shape[1]} cols")
