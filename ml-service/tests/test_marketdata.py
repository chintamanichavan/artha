"""Holding a position from one open to another."""

import numpy as np
import pandas as pd
import pytest

import marketdata


def _data(close, opn=None):
    days = pd.bdate_range("2021-01-04", periods=len(close))
    c = pd.DataFrame({"A": close}, index=days)
    o = pd.DataFrame({"A": opn if opn is not None else close}, index=days)
    return {"close": c, "open": o, "dividend": pd.DataFrame(0.0, index=days, columns=["A"])}, days


def test_a_name_that_stops_trading_is_sold_at_its_last_close():
    data, days = _data([100.0, 104.0, 90.0, np.nan, np.nan])
    assert marketdata.hold(data, "A", days[0], days[4]) == pytest.approx(-0.10)


def test_no_open_to_buy_at_means_no_position():
    data, days = _data([100.0, 101.0, 102.0], opn=[np.nan, 101.0, 102.0])
    assert np.isnan(marketdata.hold(data, "A", days[0], days[2]))


def test_month_ends_are_the_last_trading_day_of_each_month():
    days = pd.bdate_range("2021-01-25", "2021-03-03")
    assert [d.date().isoformat() for d in marketdata.month_ends(days)] == \
        ["2021-01-29", "2021-02-26", "2021-03-03"]


def test_schedule_marks_the_live_month_and_skips_a_month_in_progress():
    days = pd.bdate_range("2021-01-04", "2021-03-31")
    ends = marketdata.month_ends(days)                  # Jan 29, Feb 26, Mar 31
    assert marketdata.schedule(days, ends, 0) == (pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01"), "202102")
    assert marketdata.schedule(days, ends, 1) == (pd.Timestamp("2021-03-01"), None, "202103")
    assert marketdata.schedule(days, ends, 2) == (None, None, "202104")     # decided, live
    part = pd.bdate_range("2021-01-04", "2021-03-25")
    assert marketdata.schedule(part, marketdata.month_ends(part), 2) is None  # March not over
