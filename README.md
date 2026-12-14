# Chemistry-resolved benchmarking and cross-database transfer of machine-learning band-gap prediction for covalent organic frameworks

Scripts used to build a multi-model benchmark of covalent organic
framework (COF) band-gap prediction, test cross-database extrapolation
to an independently labeled external cohort, and diagnose the mechanisms
behind the observed transfer failure.

See `data/sources.md` for exactly where to obtain the raw input data (not
redistributed here in full) and how to lay it out under `data/raw/`. The
processed, analysis-ready tables this pipeline actually trains and tests
on are included directly in `data/processed/`.

## Pipeline order

1. `01_build_dataset.py` -- builds the training set (CoRE-COF v5.0,
   DFT-labeled band gaps) and the external test set (non-overlapping
   CoRE-COF v5.0 + CURATED-COF structures, independently labeled), with
   full provenance tagging per row.
2. `02_feature_alignment_check.py` -- determines the common, numeric,
   non-leaky feature set usable in both the training and external tables.
3. `03_benchmark_models.py` -- trains sixteen regressor families, reports
   the full metric battery (MAE, RMSE, R^2, MAPE, SMAPE, MSLE, MASE,
   MAD) under family-grouped 5-fold cross-validation and under external
   extrapolation, with a 2000-resample cluster bootstrap for both.
4. `04_failure_mode_diagnosis.py` -- tests three candidate explanations
   for the external failure (feature-space novelty, label-range
   mismatch, boron-composition representation) against the real data.
5. `05_sensitivity_analysis.py` -- residual-concentration check,
   cross-model permutation-importance agreement (all sixteen models),
   and a feature-group ablation (structural vs. node-electronic vs.
   linker-electronic vs. interaction descriptors).
6. `06_combined_correction_and_chemistry_holdout.py` -- tests whether
   feature selection and per-source offset calibration compound, and
   runs a leave-one-linkage-chemistry-out extrapolation test using only
   the training data.
7. `07_generate_tables.py` -- compiles the summary tables from the
   saved results above.
8. `08_generate_figures.py` -- the core benchmark, parity, ablation,
   calibration, and chemistry-holdout figures.
9. `09_additional_figures_and_tables.py` -- dataset-characterization,
   mechanism, and covariate-shift figures, each showing information not
   duplicated in any other figure.
10. `10_cross_model_and_family_size_figures.py` -- a three-model view of
    the chemistry-holdout result, and the training set's chemical-family
    size distribution.
11. `11_uq_and_influence.py` -- RandomForest tree-spread uncertainty
    calibration against actual external error, and a Cook's-distance
    influence-cleaning check, refitting with the most influential
    training structures removed.
12. `12_schematic_figure.py` -- produces the study-design overview figure.

## Data

- `data/processed/train_core_cof_v5.csv` -- 216 CoRE-COF v5.0 structures,
  72 chemical families, real DFT band-gap labels, 83 usable features.
- `data/processed/external_test_curatedcof_corecof.csv` -- 320
  non-overlapping structures (98 CoRE-COF v5.0, 222 CURATED-COF), real
  DFT band-gap labels independently reported by Wei et al. (2025).
- `data/processed/*.json` -- the full numeric results of every analysis
  listed above, which `07_generate_tables.py` and the figure scripts read
  directly (nothing in the output tables/figures is recomputed from a
  different source than what is here).
- `tables/*.csv` -- every summary table this pipeline produces, in the
  same form.

## Environment

Python 3.11, scikit-learn, pandas, numpy, scipy, xgboost, lightgbm,
matplotlib. No commercial software was used.

## Data and Software Availability

All data and software used here are free, open, and already public;
nothing proprietary or confidential was used or is required to reproduce
any number, table, or figure in this repository.
