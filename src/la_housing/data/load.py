"""Load and validate the cleaned LA housing modeling table.

This is the single entry point for the analysis. It reads the committed cleaned table,
recovers longitude/latitude from the serialized geometry, enforces data-quality
contracts, and returns a tidy frame ready for feature building. No network, no keys.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import MODELING_TABLE, TARGET
from .geometry import point_lonlat


@dataclass
class Dataset:
    """A validated modeling dataset."""

    frame: pd.DataFrame  # cleaned rows, includes target, features, lon/lat
    target: str = TARGET

    @property
    def n(self) -> int:
        return len(self.frame)

    @property
    def y(self) -> pd.Series:
        return self.frame[self.target]

    @property
    def coords(self) -> np.ndarray:
        return self.frame[["longitude", "latitude"]].to_numpy()


def load_modeling_frame(path=MODELING_TABLE) -> Dataset:
    """Load the cleaned table, recover coordinates, and validate."""
    df = pd.read_csv(path, low_memory=False)

    # Recover house coordinates from the R-serialized point geometry.
    lonlat = point_lonlat(df["house_geometry"])
    df = pd.concat([df, lonlat], axis=1)

    df = _coerce_types(df)
    df = _repair_crime(df)
    df = _basic_quality_filter(df)
    _validate(df)
    return Dataset(frame=df.reset_index(drop=True))


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # yearBuilt occasionally lands as float/str; make numeric.
    for col in ["yearBuilt"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Categorical string columns.
    for col in ["city", "levels", "event"]:
        df[col] = df[col].astype("string").fillna("Unknown")
    return df


def _repair_crime(df: pd.DataFrame) -> pd.DataFrame:
    """Repair the mean-imputed crime features in the cleaned table.

    Tracts with zero matched crime incidents carry the *column mean* of
    ``violent_crime_count`` rather than a structural zero, which shows
    up as ~1,000 rows sharing one magic constant and breaking the identity
    ``per_person == count / population``. Rather than trust an inverted signal, we detect
    those rows (broken identity or missing), reset the crime fields to missing, and add a
    ``crime_missing`` flag. The CV-internal median imputer then fills them fold-by-fold with
    no leakage.
    """
    df = df.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        implied = df["violent_crime_count"] / df["population"]
    broken = (df["violent_crime_per_person"] - implied).abs() > 1e-6
    missing = broken | df["violent_crime_count"].isna() | df["violent_crime_per_person"].isna()
    df["crime_missing"] = missing.astype(int)
    df.loc[missing, ["violent_crime_count", "violent_crime_per_person"]] = np.nan
    df.attrs["crime_repaired"] = int(missing.sum())
    return df


def _basic_quality_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that cannot support the analysis (missing target or coordinates)."""
    before = len(df)
    df = df[df[TARGET].notna()]
    df = df[df["longitude"].notna() & df["latitude"].notna()]
    # Clip to a generous LA-County bounding box to drop any geocoding escapees.
    df = df[df["longitude"].between(-119.5, -117.0) & df["latitude"].between(33.0, 35.2)]
    df.attrs["rows_dropped_quality"] = before - len(df)
    return df


def _validate(df: pd.DataFrame) -> None:
    """Data-quality contracts; fail loudly if the input is not what we expect."""
    assert len(df) > 3000, f"unexpectedly few rows: {len(df)}"
    assert df[TARGET].notna().all(), "target has missing values after filtering"
    # log(price/sqft) should be in a sane band (exp(1)~$3 .. exp(9.5)~$13k per sqft).
    assert df[TARGET].between(0.5, 9.5).mean() > 0.99, "target out of expected range"
    # No exact duplicate listings.
    assert df["streetAddress"].is_unique, "duplicate street addresses present"


# Columns whose example values identify a specific home; redacted from published tables.
_REDACT_EXAMPLE = {"streetAddress", "house_geometry", "census_geometry", "longitude", "latitude"}


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Compact variable table (type, missingness, summary) for the paper/data card.

    Example values for identifying columns (address, coordinates, geometry) are redacted so
    the committed table never exposes a specific property.
    """
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "variable": col,
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "n_unique": int(s.nunique()),
                "example": "(redacted)" if col in _REDACT_EXAMPLE else _example(s),
            }
        )
    return pd.DataFrame(rows)


def tract_polygons(df: pd.DataFrame):
    """Parse the unique census-tract polygons for use as a map basemap."""
    from .geometry import parse_polygon
    polys = []
    for txt in df["census_geometry"].dropna().unique():
        p = parse_polygon(txt)
        if p is not None:
            polys.append(p)
    return polys


def _example(s: pd.Series):
    v = s.dropna()
    if v.empty:
        return ""
    if pd.api.types.is_numeric_dtype(v):
        return round(float(v.iloc[0]), 3)
    return str(v.iloc[0])[:24]
