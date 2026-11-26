"""Low beta: betting against beta on S&P 500 stocks.

After Frazzini and Pedersen, "Betting Against Beta", Journal of Financial
Economics 111 (2014) 1-25.

Beta (their eq. 14-15): volatility from one year of daily log returns,
correlation with the market from five years of overlapping three-day log
returns (slow to react, but robust to stale prices), then shrunk toward 1:

    beta_ts = corr * vol_stock / vol_market,  beta = 0.6 * beta_ts + 0.4

Portfolio (their eq. 16-17): rank the betas; the stocks above the middle
rank form the high leg and those below the low leg, each weighted by its
distance from the middle rank and summing to 1. Each leg is levered to a
beta of 1, so the book has no market beta but is not dollar-neutral:

    r_BAB = (r_L - r_f) / beta_L - (r_H - r_f) / beta_H

The market is SPY's total return. Universe, fills and delistings are as for
momentum: bought at the next open, sold at the open after the next month-end.

Gate (fixed before the first run, 2026-11-25): monthly correlation of at
least 0.6 with AQR's US BAB factor. First run: 0.58 over 2008-01 to 2026-08
(Sharpe -0.01 against AQR's 0.41). Missed, so BAB stays out of the book
until the miss is understood. AQR's US factor ranks all US stocks, mostly
small ones; this one ranks only the S&P 500.

Diagnosis (2026-11-25): the book is not market-neutral after the fact.
Regressed on AQR's US market factor, its beta is -0.36 (AQR's BAB: -0.04).
Shrinking toward 1 squeezes the spread: the legs' shrunk betas average 0.80
and 1.32, unshrunk about 0.67 and 1.53, so the long leg's $1.25 carries 0.83
of market and the short leg's $0.76 carries 1.16: a net -0.33. Shrinkage
suits AQR's mostly small, noisy stocks; five-year betas of S&P names are
steadier. Survivor bias is not the cause: the gap does not narrow after
2016. Removing or changing the shrinkage would be a second recorded trial.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

import identity
import momentum
import scorecard
from marketdata import cash, hold, load, month_ends

MARKET = "SPY"
VOL_DAYS, VOL_MIN = 252, 120          # one year of daily returns, six months at least
CORR_DAYS, CORR_MIN = 1260, 750       # five years of 3-day returns, three at least
SHRINK = 0.6                          # weight on the time-series beta (eq. 15)


def log_returns(data: dict) -> pd.DataFrame:
    """Daily total log returns, the dividend counted on its ex-date."""
    c, dv = data["close"], data["dividend"]
    return np.log((c + dv) / c.shift(1))


def _corr(x: np.ndarray, y: np.ndarray, least: int) -> np.ndarray:
    """Column-wise correlation of x (days x stocks) with y (days), using the
    days both have; NaN where fewer than `least` such days."""
    both = ~np.isnan(x) & ~np.isnan(y)[:, None]
    n = both.sum(0)
    xs, ys = np.where(both, x, 0.0), np.where(both, y[:, None], 0.0)
    mx, my = xs.sum(0) / np.maximum(n, 1), ys.sum(0) / np.maximum(n, 1)
    dx, dy = np.where(both, x - mx, 0.0), np.where(both, y[:, None] - my, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):   # no shared days: masked below
        r = (dx * dy).sum(0) / np.sqrt((dx * dx).sum(0) * (dy * dy).sum(0))
    return np.where(n >= least, r, np.nan)


def betas(logret: pd.DataFrame, d: pd.Timestamp, symbols: list[str],
          shrink: float = SHRINK) -> dict[str, float]:
    """symbol -> shrunk beta at d, from data up to d only."""
    past = logret.loc[:d]
    mkt = past[MARKET].to_numpy()
    x = past[symbols].to_numpy()
    recent, rmkt = x[-VOL_DAYS:], mkt[-VOL_DAYS:]
    vol = np.nanstd(recent, axis=0, ddof=1)
    vol[(~np.isnan(recent)).sum(0) < VOL_MIN] = np.nan
    vol_m = np.nanstd(rmkt, ddof=1)
    three = pd.DataFrame(x[-(CORR_DAYS + 2):]).rolling(3).sum().to_numpy()[2:]
    three_m = pd.Series(mkt[-(CORR_DAYS + 2):]).rolling(3).sum().to_numpy()[2:]
    rho = _corr(three, three_m, CORR_MIN)
    raw = rho * vol / vol_m
    return {s: float(shrink * b + (1 - shrink)) for s, b in zip(symbols, raw) if not np.isnan(b)}


def legs(beta: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """Low and high legs (eq. 16): weights by distance from the middle rank,
    each leg summing to 1."""
    if len(beta) < 2:
        return {}, {}
    z = pd.Series(beta).rank()
    dist = z - z.mean()
    k = 2 / dist.abs().sum()
    low, high = (k * (-dist).clip(lower=0)), (k * dist.clip(lower=0))
    return low[low > 0].to_dict(), high[high > 0].to_dict()


def book(data: dict, members: Callable[[str], list[str]], names,
         shrink: float = SHRINK) -> pd.DataFrame:
    """One row per holding month: the BAB return, both legs' betas and
    dollars, and how many names each leg held."""
    logret = log_returns(data)
    days = data["close"].index
    ends = month_ends(days)
    rows = []
    for i in range(len(ends) - 1):
        d, nxt = ends[i], ends[i + 1]
        after_d, after_nxt = days[days > d], days[days > nxt]
        if not len(after_d) or not len(after_nxt):
            break
        entry, exit_ = after_d[0], after_nxt[0]
        names_now = [s for s in momentum.universe(data, d, members(d.date().isoformat()), names)
                     if s != MARKET]
        beta = betas(logret, d, names_now, shrink)
        low, high = legs(beta)
        if not low or not high:
            continue
        rf = cash(data["tbill"], entry, exit_)

        def leg_return(w):
            got = {s: hold(data, s, entry, exit_) for s in w}
            return sum(w[s] * (0.0 if np.isnan(r) else r) for s, r in got.items())

        b_low = sum(w * beta[s] for s, w in low.items())
        b_high = sum(w * beta[s] for s, w in high.items())
        r = (leg_return(low) - rf) / b_low - (leg_return(high) - rf) / b_high
        rows.append({"decided": d.date().isoformat(), "month": nxt.strftime("%Y%m"),
                     "bab": float(r), "beta_low": b_low, "beta_high": b_high,
                     "long_dollars": 1 / b_low, "short_dollars": 1 / b_high,
                     "n": len(beta)})
    return pd.DataFrame(rows)


def run(known_by: str | None = None) -> pd.DataFrame:
    """The book over every S&P member the store has prices for."""
    lists = scorecard.membership()
    ever = sorted({scorecard.sec_ticker(t) for ts in lists["tickers"] for t in ts} | {MARKET})
    data = load(ever, known_by)
    names = identity.Map(identity.history())

    def members(day: str) -> list[str]:
        known = lists[lists["date"] <= pd.Timestamp(day)]
        return list(known.iloc[-1]["tickers"]) if len(known) else []

    return book(data, members, names)
