"""Leakage-free preprocessing.

Every transformation that learns parameters from the data (imputation medians, scaling
statistics, one-hot vocabularies, PCA rotations) is packaged into an sklearn
``ColumnTransformer`` so it is fit *only* on the training portion of each CV fold,
preventing the classic leak of standardizing, imputing, or selecting feature radii on
the full dataset before cross-validating.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ..config import FeatureSpec

# Strongly right-skewed positive features get a log1p before scaling. Documented and
# reversible, this transform stabilizes variance while keeping coefficients interpretable.
SKEWED = {
    "population",
    "density_per_mi2",
    "violent_crime_count",
    "median_income",
    "park_acres_within_2miles",
    "top_1000_restaurants_3miles",
    "foreclosures_within_1mile",
    "livingArea",
}


def _log1p_safe(x):
    # Guard against tiny negatives from float noise; features here are non-negative.
    return np.log1p(np.clip(x, a_min=0, a_max=None))


def make_preprocessor(
    spec: FeatureSpec,
    scale: bool = True,
    min_city_frequency: int = 10,
    drop_first: bool = False,
) -> ColumnTransformer:
    """Build a fold-safe preprocessor for the given feature groups.

    Parameters
    ----------
    spec : FeatureSpec
        Which columns are numeric / categorical / binary.
    scale : bool
        Standardize numeric features. Needed for linear / PCA / k-means; harmless but
        omitted for tree ensembles to keep splits on the natural scale.
    min_city_frequency : int
        Collapse cities rarer than this into an ``infrequent`` bucket, taming the
        152-level cardinality and preventing singleton dummies from leaking fold-specific
        signal.
    drop_first : bool
        Drop one reference level per categorical. Required for the OLS hedonic design so
        the dummy set plus the intercept is not rank-deficient (the "dummy-variable trap"). Left off for regularized / tree models,
        which tolerate the redundant column.
    """
    skewed = [c for c in spec.numeric if c in SKEWED]
    plain = [c for c in spec.numeric if c not in SKEWED]

    def num_pipe(log: bool) -> Pipeline:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if log:
            steps.append(
                ("log1p", FunctionTransformer(_log1p_safe, feature_names_out="one-to-one"))
            )
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_city_frequency,
                    drop="first" if drop_first else None,
                    sparse_output=False,
                ),
            ),
        ]
    )

    bin_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])

    transformers = []
    if skewed:
        transformers.append(("num_skew", num_pipe(log=True), skewed))
    if plain:
        transformers.append(("num", num_pipe(log=False), plain))
    if spec.categorical:
        transformers.append(("cat", cat_pipe, spec.categorical))
    if spec.binary:
        transformers.append(("bin", bin_pipe, spec.binary))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
