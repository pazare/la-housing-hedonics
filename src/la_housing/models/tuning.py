"""Exhaustive, honestly-evaluated technique sweep.

The baseline (``evaluation.py``) fixes sensible hyperparameters. Here we let each learner
tune itself and report *nested* cross-validated performance: an inner search picks
hyperparameters on the training portion of every outer fold, so nothing is tuned on the
data it is scored on. We run the sweep under both random and spatial-block outer folds, so
the reader sees the tuned-and-honest ceiling in each regime. This is the protocol advocated
for model selection in Kuhn & Johnson (2013) and Hastie, Tibshirani & Friedman (2009).

Heavy by design (built for an overnight run); use ``.venv/bin/python``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from ..config import SEED, FeatureSpec
from ..data.load import Dataset
from ..features.build import make_preprocessor
from .evaluation import pooled_scores
from .spatial import spatial_blocks

try:
    from lightgbm import LGBMRegressor
    _HAVE_LGBM = True
except Exception:  # pragma: no cover
    _HAVE_LGBM = False


def _pipe(spec: FeatureSpec, estimator, scale: bool) -> Pipeline:
    return Pipeline([("pre", make_preprocessor(spec, scale=scale)), ("m", estimator)])


def learner_space(spec: FeatureSpec) -> dict[str, dict]:
    """Each learner: its pipeline and a randomized hyperparameter search space."""
    zoo = {
        "Elastic Net": dict(
            est=ElasticNet(max_iter=30000, random_state=SEED), scale=True,
            space={"m__alpha": loguniform(1e-4, 1e1), "m__l1_ratio": uniform(0.05, 0.9)}),
        "KNN": dict(
            est=KNeighborsRegressor(), scale=True,
            space={"m__n_neighbors": randint(3, 40), "m__weights": ["uniform", "distance"],
                   "m__p": [1, 2]}),
        "SVR (RBF)": dict(
            est=SVR(cache_size=500), scale=True, n_iter=12,
            space={"m__C": loguniform(1e-1, 1e3), "m__gamma": loguniform(1e-4, 1e0),
                   "m__epsilon": loguniform(1e-3, 3e-1)}),
        "Random Forest": dict(
            est=RandomForestRegressor(n_jobs=1, random_state=SEED), scale=False,
            space={"m__n_estimators": [400, 700], "m__max_features": ["sqrt", 0.3, 0.5],
                   "m__min_samples_leaf": randint(1, 20), "m__max_depth": [None, 15, 25]}),
        "Extra Trees": dict(
            est=ExtraTreesRegressor(n_jobs=1, random_state=SEED), scale=False,
            space={"m__n_estimators": [400, 700], "m__max_features": ["sqrt", 0.3, 0.5],
                   "m__min_samples_leaf": randint(1, 20)}),
        "Hist Gradient Boosting": dict(
            est=HistGradientBoostingRegressor(random_state=SEED), scale=False,
            space={"m__learning_rate": loguniform(1e-2, 3e-1),
                   "m__max_leaf_nodes": randint(15, 128),
                   "m__l2_regularization": loguniform(1e-3, 1e1),
                   "m__max_iter": [300, 600]}),
        "XGBoost": dict(
            est=XGBRegressor(objective="reg:squarederror", n_jobs=1, random_state=SEED,
                             verbosity=0), scale=False,
            space={"m__n_estimators": [400, 800], "m__max_depth": randint(3, 8),
                   "m__learning_rate": loguniform(1e-2, 3e-1), "m__subsample": uniform(0.6, 0.4),
                   "m__colsample_bytree": uniform(0.6, 0.4), "m__reg_lambda": loguniform(1e-1, 1e1)}),
        "MLP": dict(
            est=MLPRegressor(max_iter=800, early_stopping=True, random_state=SEED), scale=True,
            n_iter=12,
            space={"m__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
                   "m__alpha": loguniform(1e-5, 1e-1),
                   "m__learning_rate_init": loguniform(1e-4, 1e-2)}),
    }
    if _HAVE_LGBM:
        zoo["LightGBM"] = dict(
            est=LGBMRegressor(n_jobs=1, random_state=SEED, verbose=-1), scale=False,
            space={"m__n_estimators": [400, 800], "m__num_leaves": randint(15, 128),
                   "m__learning_rate": loguniform(1e-2, 3e-1), "m__subsample": uniform(0.6, 0.4),
                   "m__colsample_bytree": uniform(0.6, 0.4), "m__reg_lambda": loguniform(1e-1, 1e1)})
    return zoo


@dataclass
class OuterPlan:
    kind: str
    splitter: object
    groups: np.ndarray | None


def outer_plans(ds: Dataset, n_splits: int | None = None,
                n_blocks: int | None = None) -> dict[str, OuterPlan]:
    from ..config import N_BLOCKS, N_OUTER
    n_splits = n_splits or N_OUTER
    n_blocks = n_blocks or N_BLOCKS
    rnd = OuterPlan("random", KFold(n_splits=n_splits, shuffle=True, random_state=SEED), None)
    blocks = spatial_blocks(ds.coords, n_blocks, seed=SEED)
    spt = OuterPlan("spatial", GroupKFold(n_splits=n_splits), blocks)
    return {"random": rnd, "spatial": spt}


def nested_cv(ds: Dataset, spec: FeatureSpec, n_iter: int = 24,
              inner_cv: int = 3, outer_splits: int = 5, log=print,
              on_row=None) -> pd.DataFrame:
    """Nested CV over every learner and both outer regimes. Returns tidy metrics.

    An inner ``RandomizedSearchCV`` tunes hyperparameters on each outer training fold;
    the tuned model is scored on the held-out outer fold. ``on_row`` (if given) is called
    with each result dict as it completes, for incremental persistence during long runs.
    """
    X, y = ds.frame[spec.all], ds.y.to_numpy()
    zoo = learner_space(spec)
    plans = outer_plans(ds, n_splits=outer_splits)
    rows = []
    for name, cfg in zoo.items():
        pipe = _pipe(spec, cfg["est"], cfg["scale"])
        search = RandomizedSearchCV(
            pipe, cfg["space"], n_iter=cfg.get("n_iter", n_iter), cv=inner_cv,
            scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1,
            refit=True, error_score="raise")
        for regime, plan in plans.items():
            try:
                oof = cross_val_predict(search, X, y, cv=plan.splitter, groups=plan.groups, n_jobs=1)
                s = pooled_scores(y, oof, groups=plan.groups)
                row = {"model": name, "cv": regime,
                       "r2_mean": s["r2"], "r2_sd": s["r2_se"],
                       "rmse_mean": s["rmse"], "n_folds": plan.splitter.get_n_splits(X, y, plan.groups)}
                rows.append(row)
                if on_row:
                    on_row(row)
                log(f"  tuned {name:22s} [{regime:7s}] R2={row['r2_mean']:+.3f}")
            except Exception as e:  # keep the sweep alive if one learner fails
                log(f"  FAILED {name} [{regime}]: {e}")
    return pd.DataFrame(rows)


def best_hyperparameters(ds: Dataset, spec: FeatureSpec, n_iter: int = 30,
                         inner_cv: int = 5, log=print) -> pd.DataFrame:
    """Fit each learner's inner search on the full sample to report chosen hyperparameters."""
    X, y = ds.frame[spec.all], ds.y.to_numpy()
    rows = []
    for name, cfg in learner_space(spec).items():
        pipe = _pipe(spec, cfg["est"], cfg["scale"])
        search = RandomizedSearchCV(
            pipe, cfg["space"], n_iter=cfg.get("n_iter", n_iter), cv=inner_cv,
            scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1, refit=False)
        try:
            search.fit(X, y)
            best = {k.replace("m__", ""): _fmt_param(v) for k, v in search.best_params_.items()}
            rows.append({"model": name, "cv_rmse": float(-search.best_score_),
                         "params": ", ".join(f"{k}={v}" for k, v in best.items())})
            log(f"  best {name}: {best}")
        except Exception as e:
            log(f"  FAILED best {name}: {e}")
    return pd.DataFrame(rows)


def _fmt_param(v):
    if isinstance(v, float):
        return round(v, 4)
    return v


def build_stack(ds: Dataset, spec: FeatureSpec):
    """A stacked super-learner over strong, diverse base learners (ridge meta).

    Uses only scikit-learn-native regressors as bases: XGBoost/LightGBM's sklearn wrappers do
    not implement the sklearn 1.7 tag API, so ``StackingRegressor`` rejects them inside a
    Pipeline. Histogram gradient boosting stands in for the boosting family.
    """
    bases = [
        ("hgb", _pipe(spec, HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=500, random_state=SEED), scale=False)),
        ("rf", _pipe(spec, RandomForestRegressor(n_estimators=500, min_samples_leaf=3,
                                                 max_features="sqrt", n_jobs=-1,
                                                 random_state=SEED), scale=False)),
        ("et", _pipe(spec, ExtraTreesRegressor(n_estimators=500, min_samples_leaf=3,
                                               max_features=0.5, n_jobs=-1,
                                               random_state=SEED), scale=False)),
        ("enet", _pipe(spec, ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=30000,
                                        random_state=SEED), scale=True)),
    ]
    return StackingRegressor(estimators=bases, final_estimator=RidgeCV(),
                             cv=5, n_jobs=1, passthrough=False)
