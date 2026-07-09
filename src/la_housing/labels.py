"""Human-readable labels for model terms in figures and tables.

The preprocessor emits transformer-prefixed names (``num__bathrooms``,
``bin__half_a_mile_from_the_coast``, ``cat__levels_One``). Publication figures should
show plain English, so this module maps raw column stems to nice labels and strips the
encoding prefixes.
"""

from __future__ import annotations

import re

NICE = {
    "yearBuilt": "Year built",
    "livingArea": "Living area (sqft)",
    "bathrooms": "Bathrooms",
    "bedrooms": "Bedrooms",
    "parking": "Parking",
    "garageSpaces": "Garage spaces",
    "hasGarage": "Has garage",
    "pool": "Pool",
    "spa": "Spa",
    "is_forAuction": "For auction",
    "hasPetsAllowed": "Pets allowed",
    "school_count": "Schools within radius",
    "school_count_5miles": "Schools within 5 mi",
    "population": "Tract population",
    "density_per_mi2": "Population density",
    "violent_crime_count": "Violent crimes (tract)",
    "violent_crime_per_person": "Violent crime rate",
    "median_income": "Median income",
    "park_acres_within_2miles": "Park acres within 2 mi",
    "top_1000_restaurants_3miles": "Top restaurants within 3 mi",
    "foreclosures_within_1mile": "Foreclosures within 1 mi",
    "miles_from_coast": "Miles from coast",
    "half_a_mile_from_the_coast": "Within 1/2 mi of coast",
    "urban_suburban": "Urban (vs suburban)",
    "private_school_within_2miles": "Private school within 2 mi",
    "levels": "Stories",
    "city": "City",
}

_PREFIX = re.compile(r"^(num_skew|num|cat|bin|remainder)__")


def pretty(term: str) -> str:
    """Turn a raw model term into a readable label."""
    if term == "const":
        return "Intercept"
    stem = _PREFIX.sub("", term)
    # Categorical one-hot: "levels_One", "city_Los Angeles".
    for key in ("levels", "city"):
        if stem.startswith(key + "_"):
            val = stem[len(key) + 1 :].replace("infrequent_sklearn", "(other)")
            return f"{NICE[key]}: {val}"
    if stem in NICE:
        return NICE[stem]
    return stem.replace("_", " ").strip().capitalize()


def prettify_column(df, col: str):
    df = df.copy()
    df[col] = df[col].map(pretty)
    return df
