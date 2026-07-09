"""Pure-logic unit tests (no data file required): geometry, projection, Moran's I,
labels, and configuration invariants."""

import numpy as np
import pytest

from la_housing import config
from la_housing.data.geometry import parse_point, parse_polygon, point_lonlat
from la_housing.labels import pretty
from la_housing.models.causal import _block_bootstrap, _theta
from la_housing.models.evaluation import pooled_scores
from la_housing.models.spatial import morans_i, project


# ---- geometry parsing ----
def test_parse_point():
    p = parse_point("c(-118.3848, 34.2128)")
    assert p is not None
    assert p.x == pytest.approx(-118.3848)
    assert p.y == pytest.approx(34.2128)


def test_point_lonlat_vectorized():
    import pandas as pd

    s = pd.Series(["c(-118.4, 34.2)", "c(-117.9, 33.9)", "garbage"])
    out = point_lonlat(s)
    assert out.loc[0, "longitude"] == pytest.approx(-118.4)
    assert np.isnan(out.loc[2, "longitude"])


def test_parse_polygon_ring():
    poly = parse_polygon("list(list(c(-118.0, -118.1, -118.2, 34.0, 34.1, 34.2)))")
    assert poly is not None and poly.is_valid


# ---- coordinate projection ----
def test_project_scales_longitude_by_cos_lat():
    coords = np.array([[-118.0, 34.0], [-119.0, 34.0]])
    xy = project(coords)
    # one degree of longitude at 34N is ~92 km (111.32 * cos(34))
    dx = abs(xy[0, 0] - xy[1, 0])
    assert dx == pytest.approx(111.32 * np.cos(np.deg2rad(34.0)), rel=1e-3)


# ---- Moran's I validation ----
def test_morans_i_gradient_and_noise():
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 10, size=(300, 2))
    gradient = coords[:, 0] + coords[:, 1] + rng.normal(0, 0.2, 300)
    noise = rng.normal(0, 1, 300)
    assert morans_i(gradient, coords, k=8).I > 0.5
    r = morans_i(noise, coords, k=8)
    assert abs(r.I) < 0.2 and r.p_value > 0.05


# ---- labels ----
def test_pooled_scores_bounds():
    y = np.linspace(0, 10, 200)
    assert pooled_scores(y, y.copy())["r2"] == pytest.approx(1.0)          # perfect
    mean_pred = np.full_like(y, y.mean())
    assert abs(pooled_scores(y, mean_pred)["r2"]) < 1e-9                    # mean -> 0
    assert pooled_scores(y, y.copy())["rmse"] == pytest.approx(0.0)


def test_dml_theta_recovers_known_effect():
    # Robinson estimator: with y_res = theta*d_res + noise, _theta ~ theta.
    rng = np.random.default_rng(0)
    n = 5000
    d_res = rng.normal(size=n)
    theta_true = 0.37
    y_res = theta_true * d_res + rng.normal(scale=0.1, size=n)
    assert _theta(y_res, d_res) == pytest.approx(theta_true, abs=0.02)
    blocks = rng.integers(0, 10, n)
    se, lo, hi = _block_bootstrap(y_res, d_res, blocks, n_boot=200)
    assert lo < theta_true < hi and se > 0


def test_pretty_strips_prefixes():
    assert pretty("num__bathrooms") == "Bathrooms"
    assert pretty("bin__half_a_mile_from_the_coast") == "Within 1/2 mi of coast"
    assert pretty("cat__levels_One") == "Stories: One"
    assert pretty("const") == "Intercept"


# ---- config invariants ----
def test_no_target_leakage_in_features():
    spec = config.feature_spec(include_location=True)
    for bad in config.LEAKAGE_COLS + config.ID_COLS + config.GEOMETRY_COLS:
        assert bad not in spec.all, f"leakage/id column {bad} present in features"


def test_location_toggle():
    with_loc = config.feature_spec(include_location=True)
    without = config.feature_spec(include_location=False)
    assert "city" in with_loc.categorical
    assert "city" not in without.categorical
