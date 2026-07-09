# What Moves the Price of a Los Angeles Home?

A reproducible **hedonic, predictive, and causal** machine-learning analysis of Los Angeles
County home prices — and a demonstration of how badly a single cross-validated $R^2$ can
mislead on spatial data. Written for **University of Chicago Booth, BUSN 41201 (Big Data)**,
May 2024, by Pablo Zavala and Will Sigal. Methods follow Taddy, *Business Data Science*.

## The headline finding

We model $\log(\text{price} / \text{ft}^2)$ for **3,804** single-family homes across **152**
LA-County cities from structural attributes plus engineered neighborhood features (coast,
schools, parks, restaurants, foreclosures, tract crime/income/density), with ~10 tuned
learners scored on pooled out-of-fold predictions.

| Evaluation regime | Best model $R^2$ | The question it answers |
|---|---|---|
| Random CV | ≈ **0.62** | price a home whose neighbors appear in the training data |
| Spatial-block CV (5-fold) | ≈ **0.43** | price homes in a partly-held-out region |
| Leave-one-region-out | → **0** | price a genuinely unseen part of the county |

Skill **degrades smoothly with extrapolation distance**: interpolation between near
neighbors, rather than transferable structure, supplies a large share of the random-CV
number. Strikingly, the **humble regularized linear model extrapolates across space best**,
out-generalizing the boosted ensembles that win the random race.

On **causation**, cross-fitted Double/Debiased ML (with spatial block-bootstrap inference)
puts the coastal premium at **≈ +30%** per square foot (direct effect; ≈ +79% total), while
the naive **private-school "premium" vanishes** once the estimate adjusts for *where*
private schools locate — prediction and causation disagree, and the paper keeps them
separate.

## Repository layout

```
├── src/la_housing/         # the analysis package
│   ├── config.py           # paths, seeds, feature groups, env-var key loading
│   ├── data/               # load + geometry parsing + quality contracts + crime repair
│   ├── features/build.py   # leakage-free ColumnTransformer (impute/scale/encode)
│   ├── models/             # evaluation (unified pooled-OOF CV, spatial spectrum),
│   │                       #   tuning (nested-CV technique sweep + stacking),
│   │                       #   causal (Double/Debiased ML), inference (hedonic+VIF),
│   │                       #   spatial (Moran's I, spatial folds), unsupervised
│   ├── viz/                # publication theme + figures (incl. tract-polygon basemaps)
│   ├── tables.py           # booktabs LaTeX table writers
│   ├── pipeline.py         # baseline analysis -> figures/ + tables/
│   └── pipeline_full.py    # FULL run: baseline + tuned sweep + causal ML (overnight)
├── paper/                  # LaTeX working paper (main.tex + sections + refs)
├── figures/  tables/       # generated (vector PDFs, .tex tables, results.json, macros.tex)
├── tests/                  # data-contract, leakage, and model-sanity tests
├── docs/                   # METHODS.md (methodology notes)
├── data/                   # raw/ stays git-ignored; see data/README.md (data card)
└── Makefile                # env / analysis / paper / test
```

## Quickstart

```bash
make env        # create an isolated .venv with pinned dependencies (+ lightgbm, optuna)
make analysis   # baseline pipeline -> figures + tables (fast, ~2 min)
make full       # full run: baseline + tuned sweep + causal ML (long; overnight)
make paper      # typeset paper/main.pdf (requires a LaTeX toolchain)
make test       # run the test suite
make all        # full + paper
```

The analysis runs **entirely offline** from one cleaned table. It runs deterministically
(single seed), and the code writes every number in the paper to `tables/macros.tex` /
`tables/results.json`, so the manuscript stays locked to the results.

## Data governance

- **Raw and home-level data stay out of the repository** (`data/raw/` sits in
  `.gitignore`). Only aggregated, license-safe tables and figures reach version control.
  See [`data/README.md`](data/README.md).
- **Credentials arrive from the environment** (`.env`, git-ignored; see `.env.example`),
  and stay out of the source. The committed analysis needs none — they matter only for
  rebuilding the dataset from raw sources.

## Authors & license

Pablo Zavala and Will Sigal. Code under the MIT License (`LICENSE`); data under their
respective third-party terms (withheld from redistribution).
