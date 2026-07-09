"""Spatial diagnostics and spatially honest cross-validation.

Home prices are strongly spatially autocorrelated, so an ordinary random K-fold puts
near-identical neighbors in both train and test and reports an optimistic out-of-sample
R^2. We therefore (a) test residuals for spatial autocorrelation with Moran's I and
(b) provide spatial *block* folds that hold out whole geographic clusters, quantifying
how much of the apparent skill is really spatial interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


def project(coords: np.ndarray) -> np.ndarray:
    """Equirectangular projection of lon/lat degrees to kilometers about the data centroid.

    Longitude degrees shrink by ``cos(latitude)`` away from the equator (~0.83 at LA's
    ~34°N), so treating raw degrees as Euclidean distorts neighbor and cluster geometry.
    We convert to an approximately metric local frame before any distance-based step
    (KNN weights, k-means blocks).
    """
    coords = np.asarray(coords, dtype=float)
    lat0 = np.deg2rad(coords[:, 1].mean())
    x = coords[:, 0] * np.cos(lat0) * 111.32  # km per degree longitude at lat0
    y = coords[:, 1] * 110.54  # km per degree latitude
    return np.column_stack([x, y])


@dataclass
class MoranResult:
    I: float
    expected_I: float
    p_value: float
    n: int
    method: str


def morans_i(
    values: np.ndarray, coords: np.ndarray, k: int = 8, seed: int = 42, permutations: int = 999
) -> MoranResult:
    """Global Moran's I under a row-standardized k-nearest-neighbor spatial weight,
    with a conditional-permutation test for significance.

    Implemented in NumPy to avoid the heavy ``libpysal``/``numba`` dependency chain
    (which pins older NumPy). Validated against a known spatial gradient (I -> +1) and
    spatial noise (I -> 0). Under row standardization the sum of weights equals ``n``,
    so ``I = (n / S0) * (z' W z) / (z'z)`` reduces to the neighbor-mean form below.
    """
    values = np.asarray(values, dtype=float)
    coords = project(coords)  # metric frame so KNN neighbors are geographically correct
    return _morans_i_knn(values, coords, k=k, permutations=permutations, seed=seed)


def _morans_i_knn(values, coords, k=8, permutations=999, seed=42) -> MoranResult:
    from sklearn.neighbors import NearestNeighbors

    n = len(values)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]  # drop self
    z = values - values.mean()
    s2 = (z**2).sum()

    def moran_stat(zv):
        num = sum(zv[i] * zv[idx[i]].mean() for i in range(n))  # row-standardized W
        return (n / n) * num / s2  # sum of row weights = n, cancels

    obs = moran_stat(z)
    rng = np.random.default_rng(seed)
    perm = np.empty(permutations)
    for p in range(permutations):
        perm[p] = moran_stat(rng.permutation(z))
    p_value = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (permutations + 1)
    return MoranResult(float(obs), -1.0 / (n - 1), float(p_value), n, "knn-permutation")


def spatial_blocks(coords: np.ndarray, n_blocks: int, seed: int = 42) -> np.ndarray:
    """Assign each point to one of ``n_blocks`` geographic clusters (for GroupKFold)."""
    km = KMeans(n_clusters=n_blocks, random_state=seed, n_init=10)
    return km.fit_predict(project(coords))
