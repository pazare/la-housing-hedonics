"""A single, uniform out-of-sample evaluation protocol for every model.

Scoring different models on incompatible protocols (bespoke fold counts, one-off splits,
early stopping that peeks at the test set) makes comparisons meaningless.
Here **every** estimator is scored on the **same folds** with the
**same metrics**, all preprocessing is fit inside each fold, and hyperparameters that need
tuning are tuned by an *inner* CV on the training portion only (nested CV). We report both
random K-fold and spatial-block K-fold so the reader can see how much apparent skill is
spatial interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from ..config import N_BLOCKS, N_OUTER, SEED, FeatureSpec
from ..data.load import Dataset
from ..features.build import make_preprocessor
from .spatial import spatial_blocks

ALPHAS = np.logspace(-4, 1, 40)


def pooled_scores(y, oof, groups=None, n_boot=400, seed=SEED) -> dict:
    """Metrics from POOLED out-of-fold predictions (one R^2 for the whole map), with a
    bootstrap standard error. Pooling avoids the instability of averaging per-fold R^2 over
    spatial folds whose test sets have wildly different variance, and makes the number
    comparable across fold/block counts. The bootstrap is block-aware: when ``groups`` is
    given we resample whole spatial blocks (a moving-block bootstrap for dependent data),
    otherwise we resample observations.
    """
    y = np.asarray(y, float)
    oof = np.asarray(oof, float)
    r2 = float(r2_score(y, oof))
    rmse = float(np.sqrt(mean_squared_error(y, oof)))
    mae = float(mean_absolute_error(y, oof))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
        for b in range(n_boot):
            drawn = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_g[g] for g in drawn])
            boots[b] = r2_score(y[idx], oof[idx])
    else:
        n = len(y)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            boots[b] = r2_score(y[idx], oof[idx])
    return {"r2": r2, "r2_se": float(np.std(boots)), "rmse": rmse, "mae": mae}


def model_zoo(spec: FeatureSpec) -> dict[str, Pipeline]:
    """Named estimators, each a fold-safe Pipeline(preprocessor -> estimator).

    Scaled preprocessing for linear/PCA models; unscaled for trees (splits are
    scale-invariant, and it keeps one-hot columns interpretable).
    """

    def pre_scaled():
        return make_preprocessor(spec, scale=True)

    def pre_tree():
        return make_preprocessor(spec, scale=False)

    def pcr():
        # Principal-component regression: #components chosen to retain 90% variance.
        return Pipeline(
            [
                ("pre", pre_scaled()),
                ("pca", PCA(n_components=0.90, svd_solver="full", random_state=SEED)),
                ("lm", LinearRegression()),
            ]
        )

    return {
        "Baseline (mean)": Pipeline(
            [("pre", pre_scaled()), ("m", DummyRegressor(strategy="mean"))]
        ),
        "OLS": Pipeline([("pre", pre_scaled()), ("m", LinearRegression())]),
        "Ridge": Pipeline([("pre", pre_scaled()), ("m", RidgeCV(alphas=ALPHAS))]),
        "LASSO": Pipeline(
            [
                ("pre", pre_scaled()),
                ("m", LassoCV(alphas=ALPHAS, cv=5, max_iter=20000, random_state=SEED)),
            ]
        ),
        "Elastic Net": Pipeline(
            [
                ("pre", pre_scaled()),
                (
                    "m",
                    ElasticNetCV(
                        alphas=ALPHAS,
                        l1_ratio=[0.2, 0.5, 0.8],
                        cv=5,
                        max_iter=20000,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "PCR (90% var)": pcr(),
        "CART": Pipeline(
            [
                ("pre", pre_tree()),
                ("m", DecisionTreeRegressor(max_depth=6, min_samples_leaf=30, random_state=SEED)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", pre_tree()),
                (
                    "m",
                    RandomForestRegressor(
                        n_estimators=500,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("pre", pre_tree()),
                (
                    "m",
                    XGBRegressor(
                        n_estimators=400,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        objective="reg:squarederror",
                        n_jobs=-1,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


@dataclass
class CVPlan:
    kind: str
    splitter: object
    groups: np.ndarray | None


# Unified evaluation folds (config.N_OUTER / config.N_BLOCKS), shared by the baseline
# benchmark and the tuned sweep so their tables are directly comparable.
def cv_plans(ds: Dataset) -> dict[str, CVPlan]:
    """Two evaluation regimes on the same data: random and spatial-block."""
    random = CVPlan("random", KFold(n_splits=N_OUTER, shuffle=True, random_state=SEED), None)
    blocks = spatial_blocks(ds.coords, N_BLOCKS, seed=SEED)
    spatial = CVPlan("spatial", GroupKFold(n_splits=N_OUTER), blocks)
    return {"random": random, "spatial": spatial}


def spatial_spectrum(ds: Dataset, spec: FeatureSpec, models: dict[str, Pipeline],
                     block_grid=(2, 3, 4, 6, 8, 12)) -> pd.DataFrame:
    """Spatial R^2 as the held-out region grows: leave-one-block-out at several block counts.

    Fewer blocks => each held-out region is larger => stricter extrapolation. This traces the
    'spatial optimism' curve from near-random down to leave-one-large-region-out.
    """
    X, y = ds.frame[spec.all], ds.y.to_numpy()
    rows = []
    for b in block_grid:
        groups = spatial_blocks(ds.coords, b, seed=SEED)
        cv = GroupKFold(n_splits=b)  # leave-one-block-out
        for name, est in models.items():
            oof = cross_val_predict(est, X, y, cv=cv, groups=groups, n_jobs=-1)
            s = pooled_scores(y, oof, groups=groups)
            rows.append({"model": name, "n_blocks": b, "held_out_frac": round(1 / b, 3),
                         "r2_mean": s["r2"], "r2_sd": s["r2_se"]})
    return pd.DataFrame(rows)


def benchmark(
    ds: Dataset, spec: FeatureSpec, plan: CVPlan, models: dict[str, Pipeline] | None = None
) -> pd.DataFrame:
    """Score every model under one plan on POOLED out-of-fold predictions.

    We concatenate each model's held-out predictions across folds and compute a single
    R^2 / RMSE / MAE, with a (block-aware) bootstrap standard error. This is more stable
    than averaging per-fold R^2 and is directly comparable across fold and block counts
    (a point raised in review). Column names (``r2_mean``/``r2_sd``/``rmse_mean``) are kept
    for the downstream tables and figures.
    """
    models = models or model_zoo(spec)
    X = ds.frame[spec.all]
    y = ds.y.to_numpy()
    rows = []
    for name, est in models.items():
        oof = cross_val_predict(est, X, y, cv=plan.splitter, groups=plan.groups, n_jobs=-1)
        s = pooled_scores(y, oof, groups=plan.groups)
        rows.append({"model": name, "cv": plan.kind,
                     "r2_mean": s["r2"], "r2_sd": s["r2_se"],
                     "rmse_mean": s["rmse"], "rmse_sd": 0.0, "mae_mean": s["mae"],
                     "n_folds": plan.splitter.get_n_splits(X, y, plan.groups)})
    return pd.DataFrame(rows).sort_values("r2_mean", ascending=False).reset_index(drop=True)
