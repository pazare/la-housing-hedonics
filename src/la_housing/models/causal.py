"""Causal machine learning: Double/Debiased ML treatment effects.

The hedonic regression reports associations. To move toward a *causal* reading of a few
policy-relevant attributes we use the partially-linear model with cross-fitted Double/
Debiased ML (Chernozhukov et al. 2018; the "orthogonal ML" of Taddy 2019, Ch. 6):

    Y = theta * D + g(X) + e,      E[e | D, X] = 0,
    D = m(X) + v,                  E[v | X] = 0.

We learn the nuisances g(X)=E[Y|X] and m(X)=E[D|X] with flexible ML (gradient boosting),
using K-fold cross-fitting so each observation is scored by models that never saw it, then
estimate theta by orthogonalized (Robinson) partialling-out. Neyman-orthogonality makes the
estimate first-order insensitive to nuisance error; cross-fitting removes own-observation
overfitting bias. Standard errors come from the influence function.

These are still observational estimates: they identify a causal effect only under
conditional ignorability given the controls X. We report them alongside the naive
difference and the OLS-adjusted coefficient to show how much adjustment moves the number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from ..config import SEED, FeatureSpec, feature_spec
from ..data.load import Dataset
from ..features.build import make_preprocessor
from .spatial import spatial_blocks

N_DML_BLOCKS = 10  # geographic blocks used only for the spatial block-bootstrap of the SE

# Note on cross-fitting: we use ordinary random K-fold cross-fitting, the Chernozhukov et al.
# (2018) standard. Its role is to avoid using an observation's own data in its nuisance
# prediction, NOT to test spatial generalization -- so nearby homes in the training folds are
# desirable (they make g(X), m(X) accurate). Spatial-block cross-fitting would be actively
# wrong here: for a spatially-determined treatment such as coastal proximity, blocking out
# whole regions destroys the propensity model and collapses the estimate back to the naive
# difference. We instead inject spatial honesty where it belongs -- the standard error --
# via a block bootstrap over geographic clusters.


def _drop_from_spec(spec: FeatureSpec, drop: set[str]) -> FeatureSpec:
    return FeatureSpec(
        numeric=[c for c in spec.numeric if c not in drop],
        categorical=[c for c in spec.categorical if c not in drop],
        binary=[c for c in spec.binary if c not in drop],
    )


@dataclass
class DMLResult:
    treatment: str
    n: int
    n_treated: int | None
    theta: float
    se: float
    ci_low: float
    ci_high: float
    naive: float          # unadjusted mean difference (binary) or OLS slope (continuous)
    ols_adjusted: float   # coefficient controlling linearly for X
    pct_effect: float | None  # for log outcome + binary treatment: 100*(exp(theta)-1)


def _crossfit_residuals(y, D, Xdf, controls: FeatureSpec, binary: bool, splits):
    """Return out-of-fold residuals (y - g(X)) and (D - m(X)) by random cross-fitting."""
    y = np.asarray(y, float)
    D = np.asarray(D, float)
    y_res = np.zeros_like(y)
    d_res = np.zeros_like(D)
    for tr, te in splits:
        pre_g = make_preprocessor(controls, scale=False)
        g = HistGradientBoostingRegressor(random_state=SEED)
        Xtr = pre_g.fit_transform(Xdf.iloc[tr])
        Xte = pre_g.transform(Xdf.iloc[te])
        g.fit(Xtr, y[tr])
        y_res[te] = y[te] - g.predict(Xte)

        pre_m = make_preprocessor(controls, scale=False)
        Xtr2 = pre_m.fit_transform(Xdf.iloc[tr])
        Xte2 = pre_m.transform(Xdf.iloc[te])
        if binary:
            m = HistGradientBoostingClassifier(random_state=SEED)
            m.fit(Xtr2, D[tr].astype(int))
            d_hat = m.predict_proba(Xte2)[:, 1]
        else:
            m = HistGradientBoostingRegressor(random_state=SEED)
            m.fit(Xtr2, D[tr])
            d_hat = m.predict(Xte2)
        d_res[te] = D[te] - d_hat
    return y_res, d_res


def _theta(y_res, d_res, idx=None):
    if idx is not None:
        y_res, d_res = y_res[idx], d_res[idx]
    return float(np.sum(d_res * y_res) / np.sum(d_res**2))


def _block_bootstrap(y_res, d_res, blocks, n_boot=1000, seed=SEED):
    """SE and percentile CI for theta by resampling whole spatial blocks (dependent data)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    idx_by_b = {b: np.where(blocks == b)[0] for b in uniq}
    thetas = np.empty(n_boot)
    for i in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_b[b] for b in drawn])
        thetas[i] = _theta(y_res, d_res, idx)
    # Robust spread (central 68%) for the SE; a few block resamples with little treatment
    # variation give heavy-tailed theta, so the raw std overstates it. CI is percentile.
    se = float(0.5 * (np.percentile(thetas, 84.1) - np.percentile(thetas, 15.9)))
    return se, float(np.percentile(thetas, 2.5)), float(np.percentile(thetas, 97.5))


def dml_plr(ds: Dataset, treatment: str, label: str, binary: bool,
            extra_drop: set[str] | None = None, n_folds: int = 5,
            controls: FeatureSpec | None = None) -> DMLResult:
    """Double ML partially-linear estimate of ``treatment`` on log price/sqft.

    Random cross-fitting (the Chernozhukov et al. standard) with gradient-boosted nuisances;
    inference by a spatial block bootstrap, since iid influence-function SEs understate
    uncertainty under the residual spatial autocorrelation we document. Pass an explicit
    ``controls`` spec to vary the adjustment set (see ``coast_robustness``)."""
    y = ds.y.to_numpy()
    D = ds.frame[treatment].to_numpy(dtype=float)
    if controls is None:
        drop = {treatment, *(extra_drop or set())}
        controls = _drop_from_spec(feature_spec(include_location=True), drop)
    Xdf = ds.frame[controls.all]

    folds = (StratifiedKFold(n_folds, shuffle=True, random_state=SEED) if binary
             else KFold(n_folds, shuffle=True, random_state=SEED))
    splits = list(folds.split(Xdf, D.astype(int) if binary else None))
    y_res, d_res = _crossfit_residuals(y, D, Xdf, controls, binary, splits)

    theta = _theta(y_res, d_res)
    blocks = spatial_blocks(ds.coords, N_DML_BLOCKS, seed=SEED)  # for spatial-cluster bootstrap
    se, ci_low, ci_high = _block_bootstrap(y_res, d_res, blocks)
    ci = (ci_low, ci_high)

    # Naive comparisons.
    if binary:
        naive = float(y[D == 1].mean() - y[D == 0].mean())
        n_treated = int(D.sum())
    else:
        naive = float(np.polyfit(D, y, 1)[0])
        n_treated = None
    # OLS coefficient controlling linearly for X. drop_first avoids a rank-deficient design.
    pre = make_preprocessor(controls, scale=True, drop_first=True)
    Xmat = pre.fit_transform(Xdf)
    design = np.column_stack([np.ones(len(y)), D, Xmat])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    ols_adj = float(beta[1])

    pct = float(100 * (np.exp(theta) - 1)) if binary else None
    return DMLResult(label, len(y), n_treated, theta, se, ci[0], ci[1], naive, ols_adj, pct)


def run_causal(ds: Dataset, log=print) -> tuple[pd.DataFrame, list[DMLResult]]:
    """Estimate the headline treatment effects and return a tidy table."""
    # Foreclosure exposure as a binary treatment derived on the fly.
    ds.frame["_any_foreclosure_1mi"] = (ds.frame["foreclosures_within_1mile"] > 0).astype(int)

    jobs = [
        dict(treatment="half_a_mile_from_the_coast", label="Within 1/2 mile of coast",
             binary=True, extra_drop={"miles_from_coast", "urban_suburban"}),
        dict(treatment="private_school_within_2miles", label="Private school within 2 mi",
             binary=True, extra_drop=set()),
        dict(treatment="_any_foreclosure_1mi", label="Any foreclosure within 1 mi",
             binary=True, extra_drop={"foreclosures_within_1mile"}),
        dict(treatment="miles_from_coast", label="Distance to coast (per mile)",
             binary=False, extra_drop={"half_a_mile_from_the_coast", "urban_suburban"}),
    ]
    results = []
    for j in jobs:
        r = dml_plr(ds, j["treatment"], j["label"], j["binary"], j["extra_drop"])
        results.append(r)
        log(f"  DML {r.treatment:32s} theta={r.theta:+.3f} (se {r.se:.3f}) "
            f"naive={r.naive:+.3f} ols={r.ols_adjusted:+.3f}")
    tbl = pd.DataFrame([{
        "Treatment": r.treatment,
        "Naive": r.naive,
        "OLS-adjusted": r.ols_adjusted,
        "Double ML": r.theta,
        "95% CI": (r.ci_low, r.ci_high),
        "% effect": r.pct_effect,
    } for r in results])
    return tbl, results


def coast_robustness(ds: Dataset, log=print) -> pd.DataFrame:
    """Coastal-premium DML under progressively richer control sets.

    Clarifies the estimand (raised in review): with only structural controls we recover
    something close to the total coastal premium; adding amenities and then city fixed effects
    isolates the *direct* effect of coastal proximity net of the channels it works through. A
    stable estimate across sets is reassuring; a shrinking one shows how much runs through
    measured amenities.
    """
    from ..config import (
        LOCATION_CATEGORICAL,
        NEIGHBORHOOD_BINARY,
        NEIGHBORHOOD_NUMERIC,
        STRUCTURAL_CATEGORICAL,
        STRUCTURAL_NUMERIC,
    )
    t = "half_a_mile_from_the_coast"
    coast_proxies = {"miles_from_coast", "urban_suburban", t}
    nbhd_num = [c for c in NEIGHBORHOOD_NUMERIC if c not in coast_proxies]
    nbhd_bin = [c for c in NEIGHBORHOOD_BINARY if c not in coast_proxies]

    sets = {
        "Structural only": FeatureSpec(STRUCTURAL_NUMERIC, STRUCTURAL_CATEGORICAL, []),
        "+ Neighborhood amenities": FeatureSpec(
            [*STRUCTURAL_NUMERIC, *nbhd_num], STRUCTURAL_CATEGORICAL, nbhd_bin),
        "+ City fixed effects (full)": FeatureSpec(
            [*STRUCTURAL_NUMERIC, *nbhd_num], [*STRUCTURAL_CATEGORICAL, *LOCATION_CATEGORICAL],
            nbhd_bin),
    }
    rows = []
    for name, controls in sets.items():
        r = dml_plr(ds, t, name, binary=True, controls=controls)
        rows.append({"Control set": name, "Double ML": r.theta, "se": r.se,
                     "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "pct": r.pct_effect})
        log(f"  coast [{name:28s}] theta={r.theta:+.3f} ({100*(np.exp(r.theta)-1):+.1f}%)")
    return pd.DataFrame(rows)
