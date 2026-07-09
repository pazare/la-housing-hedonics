"""Shared fixtures. Data-dependent tests skip gracefully when the (git-ignored) cleaned
table is absent, so the pure-logic tests still run in CI without the data."""

import warnings

import pytest

warnings.filterwarnings("ignore")

from la_housing.config import MODELING_TABLE  # noqa: E402

requires_data = pytest.mark.skipif(
    not MODELING_TABLE.exists(),
    reason=f"cleaned modeling table not present at {MODELING_TABLE} (data is git-ignored)",
)


@pytest.fixture(scope="session")
def dataset():
    if not MODELING_TABLE.exists():
        pytest.skip("modeling table not present")
    from la_housing.data.load import load_modeling_frame

    return load_modeling_frame()
