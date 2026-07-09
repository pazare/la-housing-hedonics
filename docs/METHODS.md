# Methods

A concise specification of the analysis pipeline. The narrative version, with results,
is the paper (`paper/main.tex`).

## Data

One cleaned table, `housing_acs_final.csv` — 3,804 Los Angeles County single-family
listings (2020–2021 vintage) with the modeling target and all engineered features.
`load.py` recovers longitude/latitude from the serialized geometry, coerces types,
clips to an LA-County bounding box, and enforces data-quality contracts (unique
addresses, target in range, no missing target/coords).

**Target.** `log(price per square foot)`, taken **once** (H1).

**Predictors.** Structural (year built, living area, baths, beds, parking, garage, pool,
spa, stories) and engineered neighborhood/spatial (school counts by radius, tract violent
crime and crime rate, ACS median income and population density, park acres within 2 mi,
top-1000 restaurants within 3 mi, foreclosures within 1 mi, miles-from-coast and a coastal
dummy, private-school proximity, urban/suburban). The listing-`event` field is **excluded**
as a non-hedonic market-state variable (L1).

## Preprocessing (leakage-free)

All learned transforms live in a `ColumnTransformer` fit only on each training fold (H6):
median imputation; `log1p` for strongly right-skewed positive features; standardization for
linear/PCA/k-means (omitted for trees); one-hot encoding with rare **city** levels collapsed
(`min_frequency=10`) and reference-level dropping for the OLS design (M9).

## Evaluation protocol

Every estimator is scored on **identical folds** (`config.N_OUTER=5`, `config.N_BLOCKS=10`)
with the **same metrics** (R², RMSE, MAE), reported as **pooled out-of-fold** values (one R²
from the concatenated held-out predictions, with a block-aware bootstrap SE — more stable than
averaging per-fold R²):

- **Random** 5-fold CV.
- **Spatial-block** 5-fold CV: folds are k-means clusters of projected coordinates, so train
  and test are largely geographically separated (H5).
- **Spatial spectrum**: leave-one-block-out R² as the number of blocks shrinks, tracing how
  skill decays with extrapolation distance.

The tuned sweep (`tuning.nested_cv`) adds elastic net, k-NN, SVR, extra trees, histogram GBM,
LightGBM, an MLP, and a stacked super-learner, each tuned by an **inner** randomized search on
every outer training fold (nested CV). Self-tuning baselines (`LassoCV`, `RidgeCV`,
`ElasticNetCV`) tune inside each fold; PCR retains 90% variance. Boosting uses fixed,
regularized settings with **no** test-set early stopping (H4).

## Inference and diagnostics

- **Hedonic OLS** with HC3 robust standard errors (NumPy implementation) on the **fully
  standardized** design (numeric *and* 0/1 columns) → per-SD, comparable associations with 95%
  CIs. Associative, not causal.
- **Causal Double ML** (`causal.dml_plr`): random cross-fitting with gradient-boosted
  nuisances; **spatial block-bootstrap** SEs; a control-set sensitivity for the coastal effect.
- **VIF** for numeric predictors surfaces the collinearity among the school and crime measures.
- **Moran's I** (row-standardized KNN weights, 999-permutation test) on **out-of-sample**
  residuals from both random and spatial CV, with a k-sensitivity check, validated against a
  known gradient.

## Reproducibility notes

Single `SEED=42`; all estimators and splitters take it explicitly. One caveat: `n_jobs=-1`
with threaded BLAS / boosting can introduce sub-1e-6 float drift run-to-run, which does not
affect any reported digit.
- **Permutation importance** (Random Forest) on a held-out split.

## Unsupervised & classification

- **k-means** with `k` chosen by silhouette over 2–8 (M4); clusters profiled and mapped.
- **Price-quartile classification** (Gaussian NB and Random Forest) under stratified CV,
  with quartile edges computed **inside** each training fold, reported against the 25%
  no-information baseline.

## Reproducibility

Single `SEED`; pinned dependencies (`requirements-lock.txt`); `make all` regenerates every
figure (`figures/`), table (`tables/*.tex`), headline number (`tables/results.json`), and
LaTeX macro (`tables/macros.tex`), then builds the paper. No network or API keys required.
