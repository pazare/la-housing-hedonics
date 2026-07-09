# Data card

## Governance policy

This repository **does not commit raw or home-level data.** The `data/raw/` directory is
git-ignored. Published results regenerate from a single cleaned modeling table,
`data/raw/housing_acs_final.csv` (3,804 LA-County single-family listings with engineered
features and point coordinates), which a collaborator with the raw sources can rebuild
with the ingestion code in `src/la_housing/data/`. Only aggregated, license-safe tables
and figures are committed (to `tables/`, `figures/`).

## Sources and licensing

| Dataset | Provider | Notes |
|---|---|---|
| `RealEstate_California.csv` | Kaggle `yellowj4acket/real-estate-california` (Zillow-derived) | Listing prices, structure. Subject to Zillow terms; not redistributed. |
| Crime 2020–present | Kaggle / City of Los Angeles open data | Incident points; aggregated to census tract as violent-crime counts. |
| 2021 Registered Foreclosures | `data.lacity.org` | Public. Counts within 1 mi of each home. |
| Recreation & Parks | `geohub.lacity.org` | Public. Park acreage within 2 mi. |
| Yelp LA restaurants | GitHub `theodoremoreland/YelpETL` | Top-1000 by rating; count within 3 mi. |
| Schools, Colleges & Universities | `data.lacounty.gov` | Public. School counts by radius; private-school proximity. |
| Redfin neighborhood market tracker | Kaggle `thuynyle/redfin-housing-market-data` | Context only. |
| ACS 5-year (2020) | U.S. Census Bureau API | `B01003_001` population, `B19013_001` median income, by tract. |
| Geocoding | Google Maps Geocoding API | Used once to geocode park/restaurant addresses. |

## Rebuilding from raw (optional)

Set `CENSUS_API_KEY` and `GOOGLE_MAPS_API_KEY` in `.env` (see `.env.example`), drop the raw
source files into `data/raw/`, and run the ingestion modules. The committed analysis does
**not** require this — it runs offline from the cleaned table.

## Key variables (`housing_acs_final.csv`)

- **Target:** `log_pricePerSquareFoot` = log(listing price / living area).
- **Structural:** `yearBuilt`, `livingArea`, `bathrooms`, `bedrooms`, `garageSpaces`,
  `pool`, `spa`, `levels`, …
- **Neighborhood (engineered):** `school_count`, `violent_crime_count`,
  `violent_crime_per_person`, `median_income`, `density_per_mi2`,
  `park_acres_within_2miles`, `top_1000_restaurants_3miles`, `foreclosures_within_1mile`,
  `miles_from_coast`, `half_a_mile_from_the_coast`, `private_school_within_2miles`.
- **Geometry:** `house_geometry` (point), `census_geometry` (tract polygon), stored as
  R-serialized strings and parsed by `src/la_housing/data/geometry.py`.

See `tables/data_dictionary.tex` for the full generated dictionary.
