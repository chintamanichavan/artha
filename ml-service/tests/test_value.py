"""Value (book-to-price) on made-up filings and prices."""

import numpy as np
import pandas as pd
import pytest

import value

DAYS = pd.bdate_range("2020-01-01", "2021-06-30")


class Names:
    def prices_belong(self, s, day):
        return True

    def owner(self, s, day):
        return hash(s)


def _filings(rows):
    return pd.DataFrame([{"symbol": s, "period_end": pd.Timestamp(p), "filed_at": pd.Timestamp(f), "value": v}
                         for s, p, f, v in rows])


def test_book_equity_is_the_latest_period_filed_before_the_day():
    f = _filings([
        ("A", "2020-03-31", "2020-05-01", 100.0),
        ("A", "2020-06-30", "2020-08-01", 120.0),
        ("A", "2020-09-30", "2020-11-02", 130.0),   # filed on the decision day: not yet known
    ])
    assert value.book_equity(f, pd.Timestamp("2020-11-02")) == {"A": 120.0}
    assert value.book_equity(f, pd.Timestamp("2020-11-03")) == {"A": 130.0}
    assert value.book_equity(f, pd.Timestamp("2020-04-30")) == {}


def _data(prices):
    close = pd.DataFrame(prices, index=DAYS)
    return {"close": close, "open": close.copy(),
            "volume": pd.DataFrame(1000.0, index=DAYS, columns=close.columns),
            "dividend": pd.DataFrame(0.0, index=DAYS, columns=close.columns),
            "tbill": pd.Series(0.0, index=DAYS)}


def _shares(day, symbols):
    return {s: {"shares": 10.0} for s in symbols}


def test_decide_buys_cheap_shorts_dear_and_skips_negative_book():
    data = _data({s: np.full(len(DAYS), 10.0) for s in ("CHEAP", "MID", "DEAR", "NEG")})
    f = _filings([("CHEAP", "2020-03-31", "2020-05-01", 300.0), ("MID", "2020-03-31", "2020-05-01", 100.0),
                  ("DEAR", "2020-03-31", "2020-05-01", 20.0), ("NEG", "2020-03-31", "2020-05-01", -50.0)])
    w = value.decide(data, pd.Timestamp("2020-06-30"), ["CHEAP", "MID", "DEAR", "NEG"], Names(), f, _shares)
    assert set(w) == {"CHEAP", "MID", "DEAR"}
    assert w["CHEAP"] == pytest.approx(1.0) and w["DEAR"] == pytest.approx(-1.0) and w["MID"] == 0


def test_decide_uses_the_days_price_not_a_stale_one():
    """Same book; the one whose price has just halved is now the cheap one."""
    a = np.full(len(DAYS), 10.0)
    b = np.full(len(DAYS), 10.0)
    b[DAYS >= "2020-06-15"] = 5.0
    f = _filings([("A", "2019-12-31", "2020-02-01", 100.0), ("B", "2019-12-31", "2020-02-01", 100.0)])
    w = value.decide(_data({"A": a, "B": b}), pd.Timestamp("2020-06-30"), ["A", "B"], Names(), f, _shares)
    assert w["B"] > 0 > w["A"]


def test_book_earns_when_cheap_stocks_rise():
    rising = 10 * np.cumprod(np.full(len(DAYS), 1.001))
    falling = 10 * np.cumprod(np.full(len(DAYS), 0.999))
    f = _filings([("CHEAP", "2019-12-31", "2020-02-01", 300.0), ("DEAR", "2019-12-31", "2020-02-01", 20.0)])
    b = value.book(_data({"CHEAP": rising, "DEAR": falling}), lambda day: ["CHEAP", "DEAR"], Names(), f, _shares)
    assert list(b.columns) == ["decided", "month", "value", "n", "members", "positions"]
    done, open_ = b[b["value"].notna()], b[b["value"].isna()]
    assert (done["value"] > 0).all()
    # Data end 30 June: May's position is sold at the 1 July open, June's is
    # live. Both are decided, neither earned yet.
    assert open_["decided"].tolist() == ["2021-05-31", "2021-06-30"]
    assert open_["positions"].iloc[-1] == {"CHEAP": 1.0, "DEAR": -1.0}
    assert b["month"].iloc[0] == "202003"       # first month-end after the first filing


@pytest.mark.skipif(not __import__("os").environ.get("ARTHA_GATES"),
                    reason="slow (about 3 minutes): set ARTHA_GATES=1 to run")
def test_value_gate_on_the_stored_data():
    """The gate fixed before the first run (experiment log, 2026-11-25):
    monthly correlation of at least 0.7 with AQR's US HML Devil."""
    import aqr
    ours = value.run().set_index("month")["value"]
    dv = aqr.parse_sheet(aqr.copies("bab")[-1], "HML Devil")
    devil = pd.Series({m: r["USA"] for m, r in dv.items() if "USA" in r})
    both = pd.concat([ours, devil], axis=1, join="inner")
    assert len(both) >= 200
    assert both.corr().iloc[0, 1] >= 0.7
