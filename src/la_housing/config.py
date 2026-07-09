"""Central configuration: paths, seeds, feature groups, and credential loading.

Everything downstream imports from here so that the pipeline is deterministic and
free of hardcoded secrets. API keys are read from the environment (see ``.env.example``)
and are *only* needed to rebuild the dataset from raw sources; the committed analysis
runs entirely offline from the cleaned modeling table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
TABLES_DIR = PROJECT_ROOT / "tables"

# The single cleaned modeling table the whole analysis reproduces from.
MODELING_TABLE = DATA_RAW / "housing_acs_final.csv"

for _d in (DATA_PROCESSED, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
N_SPLITS = 10  # folds for the internal Moran cross_val_predict
# The single, shared outer-evaluation design used by BOTH the baseline benchmark and the
# tuned sweep, so their tables are directly comparable (raised in review):
N_OUTER = 5  # outer CV folds (random and spatial)
N_BLOCKS = 10  # k-means geographic blocks for spatial CV / cross-fitting

# --------------------------------------------------------------------------- #
# Target and feature groups
# --------------------------------------------------------------------------- #
TARGET = "log_pricePerSquareFoot"

# Columns that must NEVER enter the design matrix.
#   - identifiers / geometry are not predictors
#   - price & pricePerSquareFoot are the target's own components (leakage)
LEAKAGE_COLS = ["price", "pricePerSquareFoot", TARGET]
ID_COLS = ["X", "streetAddress"]
GEOMETRY_COLS = ["house_geometry", "census_geometry"]

# Structural (on-property) predictors.
STRUCTURAL_NUMERIC = [
    "yearBuilt",
    "livingArea",
    "bathrooms",
    "bedrooms",
    "parking",
    "garageSpaces",
    "hasGarage",
    "pool",
    "spa",
    "is_forAuction",
    "hasPetsAllowed",
]
# NOTE: we exclude the listing-event field ("Sold"/"Listed for sale"/...): it describes
# a market/transaction *state* rather than a hedonic attribute of the home or
# neighborhood, and it confounds the price interpretation.
STRUCTURAL_CATEGORICAL = ["levels"]

# Engineered neighborhood / spatial predictors.
NEIGHBORHOOD_NUMERIC = [
    "school_count",
    "school_count_5miles",
    "population",
    "density_per_mi2",
    "violent_crime_count",
    "violent_crime_per_person",
    "median_income",
    "park_acres_within_2miles",
    "top_1000_restaurants_3miles",
    "foreclosures_within_1mile",
    "miles_from_coast",
]
NEIGHBORHOOD_BINARY = [
    "half_a_mile_from_the_coast",
    "urban_suburban",
    "private_school_within_2miles",
    "crime_missing",  # flags rows whose crime value arrived mean-imputed (see load._repair_crime)
]

# High-cardinality location identifier used for the "with / without location" contrast.
LOCATION_CATEGORICAL = ["city"]


@dataclass(frozen=True)
class FeatureSpec:
    """Groups of columns for a given model configuration."""

    numeric: list[str]
    categorical: list[str]
    binary: list[str]

    @property
    def all(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.binary]


def feature_spec(include_location: bool = True) -> FeatureSpec:
    """Feature groups. ``include_location`` toggles the 152-level ``city`` dummy block.

    Fitting one model with city and one without measures how much predictive power
    the coarse neighborhood identifier carries on its own.
    """
    numeric = [*STRUCTURAL_NUMERIC, *NEIGHBORHOOD_NUMERIC]
    binary = [*NEIGHBORHOOD_BINARY]
    categorical = [*STRUCTURAL_CATEGORICAL]
    if include_location:
        categorical = [*categorical, *LOCATION_CATEGORICAL]
    return FeatureSpec(numeric=numeric, categorical=categorical, binary=binary)


# --------------------------------------------------------------------------- #
# Credentials (only for optional raw rebuild; never hardcoded, never committed)
# --------------------------------------------------------------------------- #
@dataclass
class Credentials:
    census_api_key: str | None = field(default=None)
    google_maps_api_key: str | None = field(default=None)

    @classmethod
    def from_env(cls) -> Credentials:
        return cls(
            census_api_key=os.environ.get("CENSUS_API_KEY"),
            google_maps_api_key=os.environ.get("GOOGLE_MAPS_API_KEY"),
        )

    def require(self, name: str) -> str:
        value = getattr(self, name)
        if not value:
            env = {
                "census_api_key": "CENSUS_API_KEY",
                "google_maps_api_key": "GOOGLE_MAPS_API_KEY",
            }[name]
            raise RuntimeError(
                f"Missing credential {name!r}. Set {env} in your environment or .env file. "
                "The committed analysis does not need this; it is only for rebuilding raw data."
            )
        return value
