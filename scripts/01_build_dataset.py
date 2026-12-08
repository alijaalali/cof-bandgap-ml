import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "COFGap"
OUT = BASE / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FEATURES = RAW / "DFT_replaced_xTB4/01_feature_table/xtb4_features.csv"
EXTERNAL_MANIFEST = RAW / "DFT_replaced_xTB6_Wei2025_external/01_prepare_cohort/external_manifest.csv"
EXTERNAL_FEATURES = RAW / "DFT_replaced_xTB8_Wei2025_725/04_features/wei725_xtb_features.csv"

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

train_rows = read_csv(TRAIN_FEATURES)
ext_manifest = read_csv(EXTERNAL_MANIFEST)
ext_features = read_csv(EXTERNAL_FEATURES)

train_ids = {r["COF"] for r in train_rows}
train_families = {r["family"] for r in train_rows}

ext_manifest_by_file = {r["filename"]: r for r in ext_manifest}

merged_external = []
skipped_overlap = 0
skipped_no_manifest = 0
source_counts = {}
for r in ext_features:
    fname = r["filename"]
    m = ext_manifest_by_file.get(fname)
    if m is None:
        skipped_no_manifest += 1
        continue
    if m.get("overlaps_xtb5_training") == "yes":
        skipped_overlap += 1
        continue
    src = m["source_database"]
    source_counts[src] = source_counts.get(src, 0) + 1
    row = dict(r)
    row["source_database"] = src
    row["cif_source"] = m["cif_source"]
    row["cof_name"] = m.get("cof_name", "")
    merged_external.append(row)

report = {
    "train_set": {
        "n_rows": len(train_rows),
        "n_families": len(train_families),
        "source": "CoRE-COF v5.0 (CoRE-COFs_DT591-v5.0), DFT band gaps from COFGap dataset_code",
    },
    "external_test_set": {
        "n_rows_in_wei725_features_file": len(ext_features),
        "n_skipped_no_manifest_match": skipped_no_manifest,
        "n_skipped_training_overlap": skipped_overlap,
        "n_final_external_rows": len(merged_external),
        "source_database_breakdown": source_counts,
        "label_provenance": "DFT band gaps as compiled/reported by Wei et al., J. Phys. Chem. C 2025, 129, 7126 (DOI 10.1021/acs.jpcc.5c01307), drawn from CURATED-COF and additional non-training CoRE-COF v5.0 structures -- NOT this program's own DFT calculation, and NOT Wei et al.'s own ML-predicted values (those are kept separately as wei2025_predicted_bandgap_eV in the manifest, for comparison only).",
    },
}

with open(OUT / "build_report.json", "w") as f:
    json.dump(report, f, indent=2)

if train_rows:
    with open(OUT / "train_core_cof_v5.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()))
        w.writeheader()
        w.writerows(train_rows)

if merged_external:
    all_keys = []
    seen = set()
    for r in merged_external:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)
    with open(OUT / "external_test_curatedcof_corecof.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(merged_external)

print(json.dumps(report, indent=2))
