"""Descriptive hedonic inference: which attributes move price, and by how much.

Cross-validation (``evaluation.py``) answers *how well can we predict*. This module
answers *what is associated with price* using an interpretable linear hedonic model with
heteroskedasticity-robust (HC3) standard errors, implemented directly in NumPy so the
result does not depend on a fragile statsmodels/scipy pin. These are in-sample
associative estimates, reported as such; we do **not** claim causal identification. We
also compute variance-inflation factors to surface multicollinearity
(``school_count`` and ``school_count_5miles`` overlap heavily).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LassoCV

from ..config import SEED, FeatureSpec
from ..data.load import Dataset
from ..features.build import make_preprocessor
from .evaluation import ALPHAS


def _design(ds: Dataset, spec: FeatureSpec, scale: bool = True, drop_first: bool = True):
    # drop_first avoids the dummy-variable trap once an intercept is added for OLS.
    pre = make_preprocessor(spec, scale=scale, drop_first=drop_first)
    X = pre.fit_transform(ds.frame[spec.all])
    names = list(pre.get_feature_names_out())
    return np.asarray(X, dtype=float), names, pre


@dataclass
class HedonicFit:
    coef_table: pd.DataFrame  # term, coef, se, t, p, ci_low, ci_high
    r2: float
    r2_adj: float
    n: int


def _ols_hc3(X: np.ndarray, y: np.ndarray):
    """OLS with HC3 (MacKinnon-White) robust covariance. X includes an intercept column."""
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # leverages h_ii = diag(X (X'X)^-1 X')
    H = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    denom = np.clip((1.0 - H) ** 2, 1e-12, None)
    meat = (X * (resid**2 / denom)[:, None]).T @ X
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tss = np.sum((y - y.mean()) ** 2)
    rss = np.sum(resid**2)
    r2 = 1 - rss / tss
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p)
    return beta, se, resid, r2, r2_adj


def fit_hedonic(ds: Dataset, spec: FeatureSpec) -> HedonicFit:
    """OLS with HC3 robust SEs and fully standardized predictors.

    We standardize the ENTIRE design after encoding -- numeric *and* the 0/1 indicator and
    one-hot columns -- so every coefficient is a per-standard-deviation effect and the
    magnitudes are genuinely comparable (a labeling point raised in review; standardizing
    only the numeric block, as before, made the ranking mix units).
    """
    X, names, _ = _design(ds, spec, scale=True)
    # Standardize all remaining unscaled (binary / one-hot) columns too.
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X - X.mean(axis=0)) / sd
    Xc = np.column_stack([np.ones(len(X)), X])
    y = ds.y.to_numpy(dtype=float)
    beta, se, resid, r2, r2_adj = _ols_hc3(Xc, y)
    df = len(y) - Xc.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=df)
    crit = stats.t.ppf(0.975, df=df)
    tbl = pd.DataFrame(
        {
            "term": ["const", *names],
            "coef": beta,
            "se": se,
            "t": t,
            "p": p,
            "ci_low": beta - crit * se,
            "ci_high": beta + crit * se,
        }
    )
    return HedonicFit(tbl, float(r2), float(r2_adj), int(len(y)))


def vif_table(ds: Dataset, spec: FeatureSpec, top: int | None = None) -> pd.DataFrame:
    """Variance-inflation factors = diagonal of the inverse predictor correlation matrix."""
    num = spec.numeric
    Z = ds.frame[num].apply(pd.to_numeric, errors="coerce")
    Z = Z.fillna(Z.median())
    R = np.corrcoef(Z.to_numpy(), rowvar=False)
    vifs = np.diag(np.linalg.pinv(R))
    out = pd.DataFrame({"feature": num, "VIF": vifs}).sort_values("VIF", ascending=False)
    return (out.head(top) if top else out).reset_index(drop=True)


def lasso_selection(ds: Dataset, spec: FeatureSpec) -> pd.DataFrame:
    """Features retained by a LassoCV fit on the full data (descriptive sparsity)."""
    X, names, _ = _design(ds, spec, scale=True)
    fit = LassoCV(alphas=ALPHAS, cv=10, max_iter=50000, random_state=SEED).fit(X, ds.y.to_numpy())
    coef = pd.Series(fit.coef_, index=names)
    nz = coef[coef.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
    return pd.DataFrame({"term": nz.index, "coef": nz.values}).assign(
        sign=lambda d: np.where(d.coef > 0, "positive", "negative")
    )
