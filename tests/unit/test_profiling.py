"""EDA helpers: the profile must find injected problems, and cleaning must remove them."""
from shelfsense.data import validate_sales
from shelfsense.profiling import clean, make_dirty, overview, profile


def test_profile_finds_injected_problems(sales):
    dirty = make_dirty(sales)
    p = profile(dirty).set_index("column")
    assert p.loc["units_sold", "missing"] > 0
    assert p.loc["units_sold", "negatives"] > 0
    assert overview(dirty)["duplicate_rows"] > 0
    assert overview(dirty)["categories_raw"] > 4


def test_cleaning_produces_valid_data(sales):
    cleaned, log = clean(make_dirty(sales))
    assert validate_sales(cleaned) == []
    assert cleaned["category"].nunique() == 4
    assert len(log) >= 6 and (log["rows"] > 0).all()


def test_cleaning_recovers_true_values(sales):
    cleaned, _ = clean(make_dirty(sales))
    m = cleaned.merge(sales[["date", "sku", "units_sold"]], on=["date", "sku"], suffixes=("", "_true"))
    assert (m["units_sold"] - m["units_sold_true"]).abs().mean() < 5
