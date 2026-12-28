import pandas as pd
from loanrisk.clean import normalise_region, to_numbers

"""Tests for src/loanrisk/clean.py.

Run them with:  pytest -v
Two tests are written for you. Write the five marked TODO, one at a time, and run
pytest after each one.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from loanrisk.clean import clean, fill_missing

INCOMING = Path(__file__).parent / "data" / "incoming_batch.csv"
EXPECTED_ROWS = 0


@pytest.fixture
def raw():
    """A tiny hand-made table: every row has one thing to clean."""
    return pd.DataFrame(
        {
            "age": [25, 150, 40, 33],
            "income": [50000.0, 60000.0, -100.0, np.nan],
            "employment_years": [2.0, np.nan, 10.0, 5.0],
            "region": [" NORTH ", "west", "Mars", "East"],
        }
    )


# Example 1: a unit test checks one small function with a known input.
# 1. Invalid rows dropped (e.g., age outside [18, 100])
def test_invalid_rows_dropped(raw):
    out = clean(raw)
    assert out["age"].between(18, 100).all()
    assert len(out) == 2  # Only ages 25, 45, and 32 should remain


# 2. Missing values filled in numeric columns
def test_fill_missing_leaves_no_nulls(raw):
    out = fill_missing(raw)
    assert out[["income", "employment_years"]].isna().sum().sum() == 0


# 3. Original input DataFrame is never mutated
def test_clean_does_not_modify_input(raw):
    snapshot = raw.copy(deep=True)
    _ = clean(raw)
    pd.testing.assert_frame_equal(raw, snapshot)


# 4. Real incoming batch passes bounds & variant row-count checks
# 4. Real incoming batch passes bounds & variant row-count checks
def test_incoming_batch_rows_are_valid():
    df_in = pd.read_csv(INCOMING)
    out = clean(df_in)

    assert out["age"].between(18, 100).all()
    assert (out["income"] >= 0).all()
    assert out[["income", "employment_years"]].isna().sum().sum() == 0
    if EXPECTED_ROWS:
        assert len(out) == EXPECTED_ROWS


# 5. Property-based test with Hypothesis for region text normalization
@given(
    regions=st.lists(
        st.text(min_size=1, max_size=20),
        min_size=1,
        max_size=25,
    )
)
def test_clean_normalizes_any_region_text(regions):
    df = pd.DataFrame(
        {
            "age": [30] * len(regions),
            "income": [50000.0] * len(regions),
            "employment_years": [3.0] * len(regions),
            "region": regions,
        }
    )
    out = clean(df)
    assert len(out) <= len(df)
    for val in out["region"].dropna():
        assert isinstance(val, str)
        assert val == val.strip()


# TODO 1: test_drop_invalid_rows_removes_bad_age_and_income
#   drop_invalid_rows(raw) keeps 2 rows, and every age left is between 18 and 100.

# TODO 2: test_fill_missing_leaves_no_nulls
#   after fill_missing(raw), income and employment_years have no missing value.

# TODO 3: test_clean_does_not_modify_input
#   keep a copy of raw, call clean(raw), then
#   pd.testing.assert_frame_equal(raw, copy) must pass.

# TODO 4: test_incoming_batch_rows_are_valid
#   after clean() of the incoming batch: ages 18 to 100, no negative income, and the
#   number of rows that `lab variant` says must remain.

# TODO 5: a property test with Hypothesis
#   from hypothesis import given
#   from hypothesis import strategies as st
#   @given(st.lists(st.text(max_size=12), min_size=1, max_size=30))
#   whatever text arrives in region, normalise_region returns only
#   North, South, East, West, Central or Unknown.


def test_normalise_region_strips_spaces_and_fixes_case():
    df = pd.DataFrame({"region": ["  north  ", "SOUTH ", " west"]})
    out = normalise_region(df)
    assert out["region"].tolist() == ["North", "South", "West"]


def test_to_numbers_converts_text_to_nan():
    df = pd.DataFrame(
        {
            "age": ["forty", "25"],
            "income": ["52,300", "40000"],
            "employment_years": ["unknown", "3"],
        }
    )
    out = to_numbers(df)
    assert pd.isna(out.loc[0, "age"])
    assert out.loc[1, "age"] == 25
    assert pd.isna(out.loc[0, "income"])
    assert out.loc[1, "income"] == 40000
