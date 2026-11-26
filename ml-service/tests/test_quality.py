"""Quality-lite on made-up company figures."""

import numpy as np
import pandas as pd
import pytest

import quality

COLS = ["net_income", "equity", "assets", "operating_cash", "gross_profit", "revenue",
        "liabilities", "current_assets", "current_liabilities", "retained_earnings", "operating_income"]


def _firm(ni, eq, assets, ocf, gp, rev, liab, ca=50.0, cl=30.0, re=40.0, oi=None):
    return dict(zip(COLS, [ni, eq, assets, ocf, gp, rev, liab, ca, cl, re, ni if oi is None else oi]))


GOOD = _firm(ni=30, eq=100, assets=200, ocf=40, gp=120, rev=200, liab=100)
MID = _firm(ni=10, eq=100, assets=200, ocf=10, gp=60, rev=200, liab=100)
JUNK = _firm(ni=-5, eq=50, assets=200, ocf=-10, gp=20, rev=200, liab=150)


def test_zscore_of_ranks():
    z = quality.zscore(pd.Series([10.0, 2.0, np.nan, 30.0]))
    assert z.tolist()[:2] == pytest.approx([0.0, -1.0]) and np.isnan(z.iloc[2]) and z.iloc[3] == pytest.approx(1.0)


def test_measures_point_the_same_way_as_quality():
    last = pd.DataFrame([GOOD, JUNK], index=["G", "J"])
    m = quality.measures(last, {"G": 0.7, "J": 1.5})
    assert (m.loc["G"] > m.loc["J"]).all()
    assert m.at["G", "acc"] == pytest.approx(-(30 - 40) / 200)     # cash ahead of earnings: good


def test_negative_equity_gives_no_return_on_equity():
    last = pd.DataFrame([_firm(ni=10, eq=-20, assets=200, ocf=10, gp=60, rev=200, liab=220)], index=["N"])
    assert np.isnan(quality.measures(last, {}).at["N", "roe"])


def test_score_orders_firms_and_drops_thin_ones():
    thin = {c: np.nan for c in COLS} | {"net_income": 5.0, "assets": 100.0, "liabilities": 50.0}
    last = pd.DataFrame([GOOD, MID, JUNK, thin], index=["G", "M", "J", "T"])
    q = quality.score(quality.measures(last, {"G": 0.8, "M": 1.0, "J": 1.4, "T": 1.0}))
    assert list(q.sort_values().index) == ["J", "M", "G"]          # T has one profit measure


def test_latest_year_merges_two_spellings_of_one_company():
    annual = pd.DataFrame([
        {"ticker": "BRK.B", "year_end": pd.Timestamp("2014-12-31"), "assets": 500.0, "equity": np.nan},
        {"ticker": "BRK-B", "year_end": pd.Timestamp("2014-12-31"), "assets": np.nan, "equity": 240.0},
        {"ticker": "BRK-B", "year_end": pd.Timestamp("2013-12-31"), "assets": 480.0, "equity": 220.0},
    ])
    last = quality.latest_year(annual)
    assert list(last.index) == ["BRK-B"]
    assert (last.at["BRK-B", "assets"], last.at["BRK-B", "equity"]) == (500.0, 240.0)


class Names:
    def prices_belong(self, s, day):
        return True

    def owner(self, s, day):
        return hash(s)


def test_book_earns_when_quality_firms_beat_junk():
    days = pd.bdate_range("2020-01-01", "2021-06-30")
    close = pd.DataFrame({"SPY": 100 * np.cumprod(np.full(len(days), 1.0003)),
                          "G": 10 * np.cumprod(np.full(len(days), 1.001)),
                          "M": np.full(len(days), 10.0),
                          "J": 10 * np.cumprod(np.full(len(days), 0.999))}, index=days)
    data = {"close": close, "open": close.copy(),
            "volume": pd.DataFrame(1000.0, index=days, columns=close.columns),
            "dividend": pd.DataFrame(0.0, index=days, columns=close.columns),
            "tbill": pd.Series(0.0, index=days)}
    firms = {"G": GOOD, "M": MID, "J": JUNK}

    def figures(day, symbols):
        return pd.DataFrame([{"ticker": s, "year_end": pd.Timestamp("2019-12-31"), **firms[s]}
                             for s in symbols if s in firms])

    b = quality.book(data, lambda day: ["G", "M", "J"], Names(), figures)
    assert list(b.columns) == ["decided", "month", "quality", "n", "members"]
    assert (b["n"] == 3).all() and (b["quality"] > 0).all()
