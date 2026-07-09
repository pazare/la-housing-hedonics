"""Parse the R-serialized geometry strings stored in the cleaned modeling table.

The source dataset stores geometries as printed R objects rather than WKT:

    house_geometry  ->  "c(-118.3848, 34.2128)"                  (a lon/lat point)
    census_geometry ->  "list(list(c(lon1, lon2, ..., latN)))"   (a tract polygon ring)

We recover clean numeric coordinates with a tolerant numeric scan. Points are exact;
for polygons the ring is the concatenation ``[lon_1..lon_k, lat_1..lat_k]`` so we split
the flat coordinate list in half.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

_NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def parse_point(text: str) -> Point | None:
    """``"c(lon, lat)"`` -> shapely ``Point(lon, lat)``."""
    if not isinstance(text, str):
        return None
    nums = _NUM.findall(text)
    if len(nums) < 2:
        return None
    lon, lat = float(nums[0]), float(nums[1])
    return Point(lon, lat)


def point_lonlat(series: pd.Series) -> pd.DataFrame:
    """Vectorized parse of a house_geometry column into ``longitude``/``latitude``."""
    lons, lats = np.full(len(series), np.nan), np.full(len(series), np.nan)
    for i, text in enumerate(series.to_numpy()):
        if isinstance(text, str):
            nums = _NUM.findall(text)
            if len(nums) >= 2:
                lons[i], lats[i] = float(nums[0]), float(nums[1])
    return pd.DataFrame({"longitude": lons, "latitude": lats}, index=series.index)


def parse_polygon(text: str) -> Polygon | None:
    """``"list(list(c(lon1..lonk, lat1..latk)))"`` -> shapely ``Polygon``.

    The flat numeric list holds all longitudes followed by all latitudes, so we split
    it in half and zip. Returns ``None`` if the ring is degenerate (<3 vertices).
    """
    if not isinstance(text, str):
        return None
    nums = [float(x) for x in _NUM.findall(text)]
    if len(nums) < 6 or len(nums) % 2 != 0:
        return None
    half = len(nums) // 2
    lons, lats = nums[:half], nums[half:]
    ring = list(zip(lons, lats, strict=False))
    if len(ring) < 3:
        return None
    try:
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if (poly.is_valid and not poly.is_empty) else None
    except Exception:
        return None
