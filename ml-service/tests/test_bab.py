"""Betting against beta on made-up stocks with known betas."""

import numpy as np
import pandas as pd
import pytest

import bab

DAYS = pd.bdate_range("2014-01-01", "2020-12-31")


class Names:
    def prices_belong(self, s, day):
        return True

    def owner(self, s, day):
        return hash(s)


def _data(true_betas, alpha=None, seed=0):
    """Stocks whose daily log return is beta x market (+ alpha a day)."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0003, 0.005, len(DAYS))
    logs = {"SPY": m}
    for s, b in true_betas.items():
        logs[s] = b * m + (alpha or {}).get(s, 0.0)
    close = pd.DataFrame({s: 100 * np.exp(np.cumsum(v)) for s, v in logs.items()}, index=DAYS)
    return {"close": close, "open": close.copy(),
            "volume": pd.DataFrame(1000.0, index=DAYS, columns=close.columns),
            "dividend": pd.DataFrame(0.0, index=DAYS, columns=close.columns),
            "tbill": pd.Series(0.0, index=DAYS)}


BETAS = {"A": 0.5, "B": 0.8, "C": 1.2, "D": 1.6}


def test_betas_recover_the_true_beta_then_shrink_toward_one():
    data = _data(BETAS)
    lr = bab.log_returns(data)
    d = DAYS[-1]
    raw = bab.betas(lr, d, list(BETAS), shrink=1.0)
    for s, b in BETAS.items():
        assert raw[s] == pytest.approx(b, rel=0.01)
    assert bab.betas(lr, d, ["A"])["A"] == pytest.approx(0.6 * 0.5 + 0.4, rel=0.01)


def test_betas_need_three_years_of_history():
    data = _data(BETAS)
    lr = bab.log_returns(data)
    assert bab.betas(lr, DAYS[700], list(BETAS)) == {}     # under 750 three-day returns


def test_betas_see_nothing_after_the_day():
    data = _data(BETAS)
    d = DAYS[1500]
    before = bab.betas(bab.log_returns(data), d, list(BETAS))
    data["close"].loc[DAYS > d, "A"] *= np.linspace(1, 5, (DAYS > d).sum())
    assert bab.betas(bab.log_returns(data), d, list(BETAS)) == before


def test_legs_weight_by_distance_from_the_middle_rank():
    low, high = bab.legs(BETAS)
    assert low == pytest.approx({"A": 0.75, "B": 0.25})
    assert high == pytest.approx({"C": 0.25, "D": 0.75})


def test_book_has_no_market_exposure_when_beta_explains_everything():
    """With unshrunk betas and returns that are all beta x market, the two
    beta-1 legs cancel: BAB earns about nothing whatever the market did.
    Exact only in log returns; a month's simple return leaves a small
    compounding gap that grows with the size of the market's move."""
    b = bab.book(_data(BETAS), lambda day: list(BETAS), Names(), shrink=1.0)
    assert len(b) > 40
    assert b["bab"].abs().median() < 0.0002
    assert b["bab"].abs().max() < 0.01
    assert b["long_dollars"].iloc[-1] > b["short_dollars"].iloc[-1]   # more long than short


def test_book_earns_when_low_beta_stocks_have_alpha():
    b = bab.book(_data(BETAS, alpha={"A": 0.0004, "B": 0.0004}), lambda day: list(BETAS), Names(), shrink=1.0)
    assert (b["bab"] > 0).mean() > 0.95
