"""Combining styles: weights, scale, netting, costs, financing."""

import numpy as np
import pandas as pd
import pytest

import combine


def _months(n, start="2010-01"):
    return [p.strftime("%Y%m") for p in pd.period_range(start, periods=n, freq="M")]


def _style(name, returns, positions):
    months = _months(len(returns))
    return pd.DataFrame({"month": months, "decided": [f"{m[:4]}-{m[4:]}-28" for m in months],
                         name: returns, "positions": positions})


def test_inverse_volatility_weights_need_a_full_window():
    rng = np.random.default_rng(1)
    window = pd.DataFrame({"calm": rng.normal(0, 0.01, 36), "wild": rng.normal(0, 0.02, 36),
                           "young": [np.nan] * 10 + list(rng.normal(0, 0.01, 26))})
    w = combine.style_weights(window)
    assert set(w) == {"calm", "wild"} and sum(w.values()) == pytest.approx(1.0)
    assert w["calm"] / w["wild"] == pytest.approx(window.wild.std() / window.calm.std())


def test_scale_hits_the_target_volatility_unless_gross_is_capped():
    window = pd.DataFrame({"a": np.tile([0.02, -0.02], 18)})     # 2% a month: 6.9% a year
    vol = 0.02 * np.sqrt(36 / 35) * np.sqrt(12)
    assert combine.scale(window, {"a": 1.0}, {"a": 2.0}) == pytest.approx(0.10 / vol)
    assert combine.scale(window, {"a": 1.0}, {"a": 4.5}) == pytest.approx(combine.GROSS_CAP / 4.5)


def test_net_adds_styles_and_cancels_opposite_bets():
    x = combine.net({"value": {"A": 0.5, "B": -0.5}, "momentum": {"A": -0.5, "C": 0.5}},
                    {"value": 0.5, "momentum": 0.5}, lev=2.0)
    assert x == pytest.approx({"A": 0.0, "B": -0.5, "C": 0.5})


def test_trade_cost_is_spread_plus_square_root_impact():
    c = combine.trade_cost({"A": 0.1}, 1_000_000, {"A": 0.02}, {"A": 10_000_000}, etfs=set())
    # $100k of a $10M-a-day stock with 2% daily swings: 2% x sqrt(0.01) = 0.2%
    assert c == pytest.approx(0.1 * (0.0002 + 0.02 * 0.1))
    bigger = combine.trade_cost({"A": 0.1}, 4_000_000, {"A": 0.02}, {"A": 10_000_000}, etfs=set())
    assert (bigger / 0.1 - 0.0002) == pytest.approx(2 * (c / 0.1 - 0.0002))   # 4x size, 2x impact


def test_book_joins_after_36_months_and_charges_trading_and_financing():
    n = 48
    rng = np.random.default_rng(2)
    a = _style("value", list(rng.normal(0.005, 0.02, n)), [{"A": 0.5, "B": -0.5}] * n)
    b = _style("momentum", list(rng.normal(0.005, 0.03, n)), [{"A": -0.5, "C": 0.5}] * n)
    day = {f"{m[:4]}-{m[4:]}-28": None for m in _months(n)}
    vol = {d: {"A": 0.02, "B": 0.02, "C": 0.02} for d in day}
    adv = {d: {"A": 1e9, "B": 1e9, "C": 1e9} for d in day}
    out = combine.book({"value": a, "momentum": b}, vol, adv, etfs=set(), sizes=(100_000,))
    assert len(out) == n - 36 and out["month"].iloc[0] == _months(n)[36]
    first, second = out.iloc[0], out.iloc[1]
    assert first["turnover"] > 0 and first["cost_100000"] > 0
    assert second["cost_100000"] < first["cost_100000"]        # only re-sizing after the build
    assert first["financing"] == pytest.approx((0.01 * first["long"] + 0.005 * first["short"]) / 12)
    assert first["net_100000"] == pytest.approx(first["gross_return"] - first["financing"] - first["cost_100000"])
    assert set(first["positions"]) == {"A", "B", "C"} and sum(first["weights"].values()) == pytest.approx(1.0)


def test_the_live_month_has_positions_but_no_return_yet():
    n = 40
    rng = np.random.default_rng(3)
    returns = list(rng.normal(0.005, 0.02, n - 2)) + [np.nan, np.nan]   # last two not earned yet
    a = _style("value", returns, [{"A": 0.5, "B": -0.5}] * n)
    out = combine.book({"value": a}, {}, {}, etfs=set(), sizes=(100_000,))
    live = out.iloc[-1]
    assert np.isnan(live["gross_return"]) and np.isnan(live["net_100000"])
    assert live["positions"]["A"] > 0 > live["positions"]["B"]


def test_stats_on_a_steady_series():
    s = combine.stats(pd.Series([0.01, -0.005] * 12))
    assert s["months"] == 24 and s["return"] == pytest.approx(0.03)
    assert s["worst_fall"] == pytest.approx(-0.005)
