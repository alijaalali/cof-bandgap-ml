import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"

with open(PROC / "train_core_cof_v5.csv", newline="") as f:
    train = list(csv.DictReader(f))
with open(PROC / "external_test_curatedcof_corecof.csv", newline="") as f:
    ext = list(csv.DictReader(f))

train_cols = set(train[0].keys())
ext_cols = set(ext[0].keys())

non_feature = {
    "COF", "family", "band_gap_eV",
    "filename", "family_proxy", "reference_bandgap_eV",
    "source_database", "cif_source", "cof_name",
}

common = sorted((train_cols & ext_cols) - non_feature)

# keep only columns that are numeric (castable to float) in BOTH files for every row
def is_numeric_everywhere(col, rows):
    for r in rows:
        v = r.get(col, "")
        if v in ("", "NA", "nan", "None"):
            return False
        try:
            float(v)
        except ValueError:
            return False
    return True

numeric_common = [c for c in common if is_numeric_everywhere(c, train) and is_numeric_everywhere(c, ext)]

report = {
    "train_only_cols": sorted(train_cols - ext_cols),
    "ext_only_cols": sorted(ext_cols - train_cols),
    "common_non_feature_excluded": sorted(common),
    "n_common_candidate_cols": len(common),
    "n_numeric_common_usable_features": len(numeric_common),
    "numeric_common_features": numeric_common,
}
print(json.dumps(report, indent=2))

with open(PROC / "feature_alignment_report.json", "w") as f:
    json.dump(report, f, indent=2)
