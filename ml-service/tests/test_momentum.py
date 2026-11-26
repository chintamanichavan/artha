"""Momentum on made-up stocks whose answers are known by hand."""

import numpy as np
import pandas as pd
import pytest

import marketdata
import momentum

DAYS = pd.bdate_range("2020-01-01", "2022-03-31")


def _price(drift):
    steps = drift + 0.005 * np.where(np.arange(len(DAYS)) % 2 == 0, 1.0, -1.0)
    return 100 * np.cumprod(1 + steps)


def _data(prices, volume=None):
    close = pd.DataFrame(prices, index=DAYS)
    return {"close": close, "open": close.copy(),
            "volume": pd.DataFrame(volume or {s: 1000.0 for s in prices}, index=DAYS),
            "dividend": pd.DataFrame(0.0, index=DAYS, columns=close.columns),
            "tbill": pd.Series(0.0, index=DAYS)}


class Names:
    """Every ticker its own company, except those listed."""
    def __init__(self, wrong=(), same=None):
        self.wrong, self.same = set(wrong), same or {}

    def prices_belong(self, s, day):
        return s not in self.wrong

    def owner(self, s, day):
        return self.same.get(s, hash(s))


def test_rank_weights_are_one_dollar_long_and_one_short():
    w = momentum.rank_weights({"A": 0.3, "B": 0.1, "C": -0.2, "D": 0.0})
    assert sum(v for v in w.values() if v > 0) == pytest.approx(1.0)
    assert sum(v for v in w.values() if v < 0) == pytest.approx(-1.0)
    assert w["A"] > w["B"] > 0 > w["D"] > w["C"]
    assert momentum.rank_weights({"A": 1.0}) == {}


def test_universe_keeps_priced_members_of_the_right_company_once():
    data = _data({"AAA": _price(0), "BRK-B": _price(0), "GOOG": _price(0), "GOOGL": _price(0),
                  "WM": _price(0), "OUT": _price(0)},
                 volume={"AAA": 1.0, "BRK-B": 1.0, "GOOG": 1.0, "GOOGL": 5.0, "WM": 1.0, "OUT": 1.0})
    d = DAYS[300]
    names = Names(wrong={"WM"}, same={"GOOG": 7, "GOOGL": 7})
    members = ["AAA", "BRK.B", "GOOG", "GOOGL", "WM", "NOPRICE"]
    assert momentum.universe(data, d, members, names) == ["AAA", "BRK-B", "GOOGL"]


def test_decide_uses_twelve_to_one_months_and_sees_nothing_later():
    prices = {"W": _price(0.002), "L": _price(-0.002), "M": _price(0.0)}
    data = _data(prices)
    ends = marketdata.month_ends(DAYS)
    index = marketdata.growth(data["close"], data["dividend"])
    w = momentum.decide(data, index, ends, 12, ["W", "L", "M"], Names())
    assert w["W"] > 0 > w["L"] and w["M"] == pytest.approx(0.0)

    late = {s: p.copy() for s, p in prices.items()}
    late["W"][DAYS > ends[12]] *= 0.01                  # a crash after the decision
    data2 = _data(late)
    index2 = marketdata.growth(data2["close"], data2["dividend"])
    assert momentum.decide(data2, index2, ends, 12, ["W", "L", "M"], Names()) == w


def test_decide_skips_the_latest_month():
    """A name that fell all year but jumped in the last month still ranks low."""
    p = _price(-0.002)
    ends = marketdata.month_ends(DAYS)
    p[(DAYS > ends[11]) & (DAYS <= ends[12])] *= 3.0
    data = _data({"J": p, "U": _price(0.001)})
    index = marketdata.growth(data["close"], data["dividend"])
    w = momentum.decide(data, index, ends, 12, ["J", "U"], Names())
    assert w["J"] < 0 < w["U"]


def test_book_earns_when_trends_carry_on():
    data = _data({"W": _price(0.002), "L": _price(-0.002), "M": _price(0.0)})
    b = momentum.book(data, lambda day: ["W", "L", "M"], Names())
    assert list(b.columns) == ["decided", "month", "momentum", "n", "members", "positions"]
    done = b[b["momentum"].notna()]
    assert (done["momentum"] > 0).all() and (b["n"] == 3).all()
    assert b["momentum"].isna().sum() == 2 and b["decided"].iloc[-1] == "2022-03-31"
    assert b["month"].iloc[0] == "202102"


def _real_data_present():
    import odds
    import pit
    import scorecard
    return ((pit.PIT_ROOT / "prices_eod").exists() and (scorecard.DATA / "sp500_members.csv").exists()
            and (odds.CACHE / "6_Portfolios_ME_Prior_12_2.zip").exists())


@pytest.mark.skipif(not _real_data_present(), reason="no stored prices or member lists")
def test_momentum_gate_on_the_stored_data():
    """The gate fixed before the first run (experiment log, 2026-11-25):
    monthly correlation of at least 0.7 with French big-cap momentum."""
    import zipfile

    import odds
    ours = momentum.run().set_index("month")["momentum"]
    z = zipfile.ZipFile(odds.CACHE / "6_Portfolios_ME_Prior_12_2.zip")   # the cached copy: no network
    f = odds.parse_french(z.read(z.namelist()[0]).decode("latin-1"))
    big = pd.Series({m: r["BIG HiPRIOR"] - r["BIG LoPRIOR"] for m, r in f.items()
                     if {"BIG HiPRIOR", "BIG LoPRIOR"} <= r.keys()})
    both = pd.concat([ours, big], axis=1, join="inner")
    assert len(both) >= 200
    assert both.corr().iloc[0, 1] >= 0.7
