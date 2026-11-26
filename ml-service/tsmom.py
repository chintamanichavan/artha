"""Trend: time-series momentum on liquid ETFs.

After Moskowitz, Ooi and Pedersen, "Time Series Momentum", Journal of
Financial Economics 104 (2012) 228-250. At each month-end, every ETF with a
year of history goes long if its past-12-month excess return is positive and
short if negative. Each position is sized so its expected volatility is 40% a
year (the paper's eq. 5), capped at CAP times the money. The book is the
equal-weighted average of the positions (the paper's diversified factor).

Volatility is the paper's eq. 1: an exponentially weighted variance of daily
returns with a 60-day centre of mass, times 261 trading days.

Trades are entered at the next day's open and held to the open after the
next month-end, the way the paper book will trade. Returns include
dividends; excess returns subtract the 4-week T-bill rate.
"""

import numpy as np
import pandas as pd

import pit_ingest
from marketdata import cash, daily_returns, growth, hold, load, month_ends, schedule

TARGET = 0.40       # annual volatility per position (MOP eq. 5)
CAP = 5.0           # most money per position, times the book; fixed before any test
COM = 60            # centre of mass of the volatility weights, in days (MOP eq. 1)
DAYS = 261          # trading days a year (MOP eq. 1)
LOOKBACK = 12       # months of past return behind the signal
CLASSES = {
    "EQ": ("SPY", "IWM", "EFA", "EEM"),
    "FI": ("TLT", "IEF", "TIP", "LQD", "HYG"),
    "CM": ("GLD", "SLV", "DBC", "USO"),
    "FX": ("UUP", "FXE", "FXY"),
}


# ── The maths ───────────────────────────────────────────────────────────────


def volatility(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised ex-ante volatility on each day (MOP eq. 1): the EWMA of
    squared deviations from the EWMA mean, delta/(1-delta) = COM."""
    return np.sqrt(DAYS * returns.ewm(com=COM, min_periods=COM).var(bias=True))


def decide(data: dict[str, pd.DataFrame], past: pd.Timestamp, d: pd.Timestamp,
           cap: float = CAP) -> dict[str, float]:
    """symbol -> position at month-end d, as a multiple of the book: the sign
    of the excess total return from past to d, sized to TARGET volatility
    and capped. Uses closes, dividends and T-bills up to d only."""
    close, div = data["close"].loc[:d], data["dividend"].loc[:d]
    sigma = volatility(daily_returns(close, div)).iloc[-1]
    index = growth(close, div)
    rf = cash(data["tbill"], past, d)
    out = {}
    for s in close.columns:
        g0, g1, v = index.at[past, s], index.at[d, s], sigma[s]
        if np.isnan(g0) or np.isnan(g1) or np.isnan(v) or v <= 0:
            continue
        out[s] = float(np.sign(g1 / g0 - 1 - rf) * min(TARGET / v, cap))
    return out


def book(data: dict[str, pd.DataFrame], cap: float = CAP) -> pd.DataFrame:
    """One row per holding month: the book's excess return, how many ETFs
    it held, its gross exposure, and each asset class's own book.

    Decided at each month-end d (decide), bought at the next day's open and
    sold at the open after the next month-end (hold). The book is the
    average of the positions' excess returns (MOP's diversified factor)."""
    days = data["close"].index
    ends = month_ends(days)
    asset_class = {s: c for c, syms in CLASSES.items() for s in syms}
    rows = []
    for i in range(LOOKBACK, len(ends)):
        sched = schedule(days, ends, i)
        if sched is None:
            break
        entry, exit_, month = sched
        d, past = ends[i], ends[i - LOOKBACK]
        weights = decide(data, past, d, cap)
        if not weights:
            continue
        row = {"decided": d.date().isoformat(), "month": month}
        if exit_ is None:          # the live month: decided, not yet earned
            row.update({"tsmom": np.nan, "n": len(weights),
                        "gross": float(np.mean([abs(w) for w in weights.values()]))})
            row.update({f"tsmom_{c}": np.nan for c in CLASSES})
            row["positions"] = {s: w / len(weights) for s, w in weights.items()}
            rows.append(row)
            continue
        rf = cash(data["tbill"], entry, exit_)
        held, by_class = {}, {c: [] for c in CLASSES}
        for s, w in weights.items():
            r = hold(data, s, entry, exit_)
            if np.isnan(r):
                continue
            held[s] = w * (r - rf)
            if s in asset_class:
                by_class[asset_class[s]].append(held[s])
        if not held:
            continue
        row.update({"tsmom": float(np.mean(list(held.values()))), "n": len(held),
                    "gross": float(np.mean([abs(weights[s]) for s in held]))})
        for c, rs in by_class.items():
            row[f"tsmom_{c}"] = float(np.mean(rs)) if rs else np.nan
        # Dollars per $1 of the style's capital: the book is the average.
        row["positions"] = {s: weights[s] / len(held) for s in held}
        rows.append(row)
    return pd.DataFrame(rows)


def run(known_by: str | None = None, cap: float = CAP) -> pd.DataFrame:
    return book(load(list(pit_ingest.TREND_ETFS), known_by), cap)
