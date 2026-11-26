"""Trend on made-up prices whose answers are known by hand."""

import numpy as np
import pandas as pd
import pytest

import marketdata
import tsmom


def _data(prices: dict[str, np.ndarray], days: pd.DatetimeIndex, dividends=None, tbill=0.0):
    close = pd.DataFrame(prices, index=days)
    div = pd.DataFrame(0.0, index=days, columns=close.columns)
    for (s, day), v in (dividends or {}).items():
        div.at[pd.Timestamp(day), s] = v
    return {"close": close, "open": close.copy(), "dividend": div,
            "tbill": pd.Series(tbill, index=days)}


def _wiggle(n, drift, size=0.01):
    """A price that moves +-size each day around a steady drift."""
    steps = drift + size * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return 100 * np.cumprod(1 + steps)


DAYS = pd.bdate_range("2020-01-01", "2021-12-31")


def test_volatility_of_a_steady_wiggle_is_its_daily_size_annualised():
    r = pd.DataFrame({"A": np.where(np.arange(600) % 2 == 0, 0.01, -0.01)})
    assert tsmom.volatility(r).iloc[-1, 0] == pytest.approx(0.01 * np.sqrt(261), rel=0.01)


def test_decide_goes_long_risers_short_fallers_sized_to_forty_percent():
    data = _data({"UP": _wiggle(len(DAYS), 0.001), "DN": _wiggle(len(DAYS), -0.001)}, DAYS)
    past, d = pd.Timestamp("2020-12-31"), pd.Timestamp("2021-12-31")
    w = tsmom.decide(data, past, d)
    sigma = 0.01 * np.sqrt(261)
    assert w["UP"] == pytest.approx(+0.40 / sigma, rel=0.02)
    assert w["DN"] == pytest.approx(-0.40 / sigma, rel=0.02)


def test_decide_caps_a_very_calm_asset():
    data = _data({"CALM": _wiggle(len(DAYS), 0.0002, size=0.0005)}, DAYS)
    w = tsmom.decide(data, pd.Timestamp("2020-12-31"), pd.Timestamp("2021-12-31"), cap=5.0)
    assert w["CALM"] == 5.0


def test_decide_sees_nothing_after_the_decision_day():
    up = _wiggle(len(DAYS), 0.001)
    crash = up.copy()
    crash[DAYS > "2021-06-30"] *= 0.1
    past, d = pd.Timestamp("2020-06-30"), pd.Timestamp("2021-06-30")
    assert tsmom.decide(_data({"A": up}, DAYS), past, d) == tsmom.decide(_data({"A": crash}, DAYS), past, d)


def test_decide_subtracts_the_t_bill_from_the_past_return():
    """A 1%-a-year riser against a 5% T-bill has a negative excess return."""
    data = _data({"A": _wiggle(len(DAYS), 0.01 / 261)}, DAYS, tbill=0.05)
    assert tsmom.decide(data, pd.Timestamp("2020-12-31"), pd.Timestamp("2021-12-31"))["A"] < 0


def test_hold_counts_dividends_after_entry_up_to_exit():
    days = pd.bdate_range("2021-01-04", periods=5)
    data = _data({"A": np.full(5, 100.0)}, days,
                 dividends={("A", days[0]): 9.0, ("A", days[2]): 1.0, ("A", days[4]): 2.0})
    # Bought at the open of days[0]: that day's dividend went to the seller.
    assert marketdata.hold(data, "A", days[0], days[4]) == pytest.approx(0.03)


def test_book_averages_positions_and_reports_each_class():
    days = pd.bdate_range("2020-01-01", "2022-03-31")
    data = _data({"SPY": _wiggle(len(days), 0.001), "TLT": _wiggle(len(days), -0.001)}, days)
    b = tsmom.book(data)
    assert list(b.columns[:5]) == ["decided", "month", "tsmom", "n", "gross"]
    assert (b["n"] == 2).all()
    done = b[b["tsmom"].notna()]
    assert (done["tsmom"] > 0).all()         # both trends carry on, long and short
    assert b["decided"].iloc[-1] == "2022-03-31" and b["tsmom"].isna().sum() == 2
    assert done["tsmom_EQ"].notna().all() and done["tsmom_FI"].notna().all()
    assert b["tsmom_CM"].isna().all()
    assert b["month"].iloc[0] == "202102"     # first decision a year after the start


def _real_data_present():
    import aqr
    import pit
    return bool(aqr.copies("tsmom")) and (pit.PIT_ROOT / "prices_eod").exists()


@pytest.mark.skipif(not _real_data_present(), reason="no stored ETF prices or AQR copy")
def test_trend_gate_on_the_stored_data():
    """The gate fixed before the first run (experiment log, 2026-11-25):
    monthly correlation with AQR's TSMOM factor of at least 0.5."""
    import aqr
    ours = tsmom.run().set_index("month")["tsmom"]
    theirs = pd.Series({m: r["TSMOM"] for m, r in aqr.parse_sheet(aqr.copies("tsmom")[-1], "TSMOM Factors").items()})
    both = pd.concat([ours, theirs], axis=1, join="inner")
    assert len(both) >= 200
    assert both.corr().iloc[0, 1] >= 0.5
