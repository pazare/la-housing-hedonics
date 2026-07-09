"""Unsupervised structure and price-tier classification.

Two classical exercises, evaluated honestly:

* **k-means** on standardized features, with ``k`` chosen by the silhouette score
  instead of hard-coded to 4, then profiled and mapped.
* **Price-quartile classification** (Naive Bayes and a calibrated alternative) evaluated
  by stratified cross-validation on held-out folds rather than a single split, with the
  target quartile computed *inside* each fold to avoid leakage. Reported against the 25%
  no-information baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from ..config import SEED, FeatureSpec
from ..data.load import Dataset
from ..features.build import make_preprocessor


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
@dataclass
class ClusterResult:
    k: int
    labels: np.ndarray
    silhouette: float
    scan: pd.DataFrame  # k vs silhouette
    profile: pd.DataFrame  # cluster means on interpretable features


def choose_and_fit_clusters(ds: Dataset, spec: FeatureSpec, k_range=None) -> ClusterResult:
    k_range = k_range or range(2, 9)
    pre = make_preprocessor(spec, scale=True)
    X = pre.fit_transform(ds.frame[spec.all])
    scan = []
    best = None
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(2000, X.shape[0]), random_state=SEED)
        scan.append({"k": k, "silhouette": sil})
        if best is None or sil > best[1]:
            best = (k, sil, km.labels_)
    k, sil, labels = best
    profile_cols = [
        c
        for c in [
            "median_income",
            "violent_crime_per_person",
            "density_per_mi2",
            "school_count",
            "miles_from_coast",
            "livingArea",
            "yearBuilt",
        ]
        if c in ds.frame.columns
    ]
    prof = ds.frame.assign(cluster=labels).groupby("cluster")[profile_cols].mean()
    prof["n"] = pd.Series(labels).value_counts().sort_index().values
    prof["mean_log_ppsf"] = (
        ds.frame.assign(cluster=labels).groupby("cluster")[ds.target].mean().values
    )
    return ClusterResult(k, labels, float(sil), pd.DataFrame(scan), prof.reset_index())


# --------------------------------------------------------------------------- #
# Price-quartile classification (leakage-free)
# --------------------------------------------------------------------------- #
@dataclass
class ClassificationResult:
    accuracy_mean: float
    accuracy_sd: float
    balanced_accuracy_mean: float
    baseline: float
    confusion: np.ndarray  # summed over folds, rows=true, cols=pred
    model: str


def classify_price_quartile(
    ds: Dataset, spec: FeatureSpec, model: str = "nb", n_splits: int = 10
) -> ClassificationResult:
    y_cont = ds.y.to_numpy()
    X_df = ds.frame[spec.all]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    # Fold-invariant quartile labels for stratification only; thresholds are refit in-fold.
    strat = pd.qcut(y_cont, 4, labels=False)

    accs, baccs = [], []
    cm_total = np.zeros((4, 4), dtype=int)
    for tr, te in skf.split(X_df, strat):
        # Compute quartile *edges* on the training fold only, then apply to test.
        edges = np.quantile(y_cont[tr], [0.25, 0.5, 0.75])
        ytr = np.digitize(y_cont[tr], edges)
        yte = np.digitize(y_cont[te], edges)
        pre = make_preprocessor(spec, scale=(model == "nb"))
        Xtr = pre.fit_transform(X_df.iloc[tr])
        Xte = pre.transform(X_df.iloc[te])
        clf = (
            GaussianNB()
            if model == "nb"
            else RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
        )
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        accs.append(np.mean(pred == yte))
        baccs.append(balanced_accuracy_score(yte, pred))
        cm_total += confusion_matrix(yte, pred, labels=[0, 1, 2, 3])
    return ClassificationResult(
        float(np.mean(accs)),
        float(np.std(accs)),
        float(np.mean(baccs)),
        0.25,
        cm_total,
        "Gaussian Naive Bayes" if model == "nb" else "Random Forest",
    )
