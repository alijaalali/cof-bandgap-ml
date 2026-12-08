# Data sources

## Training set construction (requires raw inputs not redistributed here)

`01_build_dataset.py` reads two external archives, expected under
`data/raw/`:

1. **CoRE-COF Database** -- `https://github.com/core-cof/CoRE-COF-Database`
   (MIT license). Used for structure geometries only (CIF files); not
   required to rebuild `train_core_cof_v5.csv` or the external test set,
   since the already-extracted feature tables are obtained from source 2
   below.
2. **COFGap** -- Zenodo record `https://doi.org/10.5281/zenodo.23331410`
   (J. Hu, P. Sarker, J. Hu, T. Wei, *DFT-free band gap prediction of
   COFs using foundation models and topological and fragment features*;
   code MIT, derived data CC BY 4.0). Download and unzip the release
   archive to `data/raw/COFGap/`, preserving its internal folder
   structure (`DFT_replaced_xTB4/`, `DFT_replaced_xTB6_Wei2025_external/`,
   `DFT_replaced_xTB8_Wei2025_725/`, etc.) exactly as released.

The external test cohort's band-gap labels are as reported by Wei et al.,
*J. Phys. Chem. C* 2025, 129, 7126 (DOI 10.1021/acs.jpcc.5c01307), drawn
from CURATED-COF (`https://github.com/danieleongari/CURATED-COFs`, MIT
license; DFT-optimized geometries hosted on Materials Cloud) and
additional, non-training CoRE-COF v5.0 structures. These are real,
independently reported DFT values, not this project's own calculation,
and not Wei et al.'s own ML-predicted values (kept separately, for
comparison only, and never used as a training or evaluation label).

## Already-processed data (included directly in this repository)

`data/processed/train_core_cof_v5.csv` and
`data/processed/external_test_curatedcof_corecof.csv` are the exact,
already-built outputs of `01_build_dataset.py` against the sources
above, included directly so every downstream script
(`02`-`09`) can be run without first re-downloading and re-extracting
the COFGap archive.
