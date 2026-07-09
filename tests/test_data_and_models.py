"""Data-contract, crime-repair, leakage, and model-sanity tests (require the data file)."""

import numpy as np
from conftest import requires_data

from la_housing.config import TARGET, feature_spec
from la_housing.features.build import make_preprocessor


@requires_data
def test_data_contracts(dataset):
    df = dataset.frame
    assert dataset.n > 3000
    assert df[TARGET].notna().all()
    assert df[TARGET].between(0.5, 9.5).mean() > 0.99
    assert df["streetAddress"].is_unique
    assert df["longitude"].between(-119.5, -117.0).all()
    assert df["latitude"].between(33.0, 35.2).all()


@requires_data
def test_crime_repair(dataset):
    df = dataset.frame
    assert "crime_missing" in df.columns
    # Flagged rows have their crime fields set to missing.
    flagged = df["crime_missing"] == 1
    assert flagged.sum() > 500
    assert df.loc[flagged, "violent_crime_count"].isna().all()
    # For non-flagged rows the identity count/population == per_person holds.
    ok = (df["crime_missing"] == 0) & df["population"].notna()
    implied = df.loc[ok, "violent_crime_count"] / df.loc[ok, "population"]
    assert np.allclose(implied, df.loc[ok, "violent_crime_per_person"], atol=1e-6)


@requires_data
def test_preprocessor_is_finite_and_fold_safe(dataset):
    spec = feature_spec(include_location=True)
    X = dataset.frame[spec.all]
    pre = make_preprocessor(spec, scale=True)
    # Fit on the first half only; transform the second half (simulating a fold boundary).
    n = len(X)
    pre.fit(X.iloc[: n // 2])
    Xt = pre.transform(X.iloc[n // 2 :])
    assert np.isfinite(Xt).all(), "preprocessed features contain non-finite values"


@requires_data
def test_model_sanity(dataset):
    from la_housing.models.evaluation import benchmark, cv_plans, model_zoo

    spec = feature_spec(include_location=True)
    zoo = model_zoo(spec)
    small = {k: zoo[k] for k in ["Baseline (mean)", "OLS", "Random Forest"]}
    res = benchmark(dataset, spec, cv_plans(dataset)["random"], models=small).set_index("model")
    assert res.loc["Baseline (mean)", "r2_mean"] < 0.05  # baseline explains ~nothing
    assert res.loc["OLS", "r2_mean"] > 0.4  # real signal
    assert res.loc["OLS", "r2_mean"] > res.loc["Baseline (mean)", "r2_mean"]


@requires_data
def test_cv_protocol_is_consistent(dataset):
    """Baseline benchmark and the tuned sweep must share the identical fold design."""
    import numpy as np

    from la_housing.config import N_BLOCKS, N_OUTER
    from la_housing.models.evaluation import cv_plans
    from la_housing.models.tuning import outer_plans
    base = cv_plans(dataset)
    tuned = outer_plans(dataset)
    for regime in ("random", "spatial"):
        assert base[regime].splitter.get_n_splits() == N_OUTER
        assert tuned[regime].splitter.get_n_splits() == N_OUTER
    assert np.array_equal(base["spatial"].groups, tuned["spatial"].groups)
    assert len(np.unique(base["spatial"].groups)) == N_BLOCKS


@requires_data
def test_spatial_cv_is_stricter_than_random(dataset):
    """The whole point: spatial-block CV should not exceed random CV for the linear model."""
    from la_housing.models.evaluation import benchmark, cv_plans, model_zoo

    spec = feature_spec(include_location=True)
    zoo = model_zoo(spec)
    only = {"OLS": zoo["OLS"]}
    plans = cv_plans(dataset)
    rnd = (
        benchmark(dataset, spec, plans["random"], models=only)
        .set_index("model")
        .loc["OLS", "r2_mean"]
    )
    spt = (
        benchmark(dataset, spec, plans["spatial"], models=only)
        .set_index("model")
        .loc["OLS", "r2_mean"]
    )
    assert spt < rnd
