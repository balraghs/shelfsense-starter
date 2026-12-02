"""Unit tests for champion–challenger rules, retirement and the fallback ladder."""
import pandas as pd

from shelfsense.lifecycle import champion_challenger, fallback_forecast, should_retire


def _holdout(dairy_challenger=100.0):
    rows = []
    for cat, ch in [("Snacks", 90.0), ("Dairy", dairy_challenger)]:
        for _ in range(10):
            rows.append({"category": cat, "actual": 100.0, "champion": 92.0, "challenger": ch})
    return pd.DataFrame(rows)


def test_better_challenger_is_sent_for_sign_off():
    assert champion_challenger(_holdout()).promote


def test_challenger_worse_on_one_category_is_blocked():
    d = champion_challenger(_holdout(dairy_challenger=80.0))
    assert not d.promote and any("Dairy" in r for r in d.reasons)


def test_change_freeze_blocks_promotion():
    assert not champion_challenger(_holdout(), freeze=True).promote


def test_failed_data_checks_block_promotion():
    assert not champion_challenger(_holdout(), data_checks_passed=False).promote


def test_retirement_reasons():
    assert should_retire(10, False, True, True) == []
    assert len(should_retire(120, True, False, False)) == 4


def test_fallback_uses_naive_when_nothing_else(sales):
    dates = [sales["date"].max() + pd.Timedelta(days=i) for i in range(1, 8)]
    fc, level = fallback_forecast(sales, None, None, dates)
    assert level == "naive" and len(fc) == 7 * sales["sku"].nunique()


def test_fallback_prefers_champion(sales):
    dates = [sales["date"].max() + pd.Timedelta(days=1)]
    champ = pd.DataFrame({"date": dates, "sku": ["SNK-001"], "forecast_units": [500.0]})
    assert fallback_forecast(sales, champ, None, dates)[1] == "champion"
