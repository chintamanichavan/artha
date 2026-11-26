"""Momentum on S&P 500 stocks.

After Asness, Moskowitz and Pedersen, "Value and Momentum Everywhere",
Journal of Finance 68 (2013). The signal is the total return from month-end
t-12 to month-end t-1, skipping the latest month (their MOM2-12: the last
month tends to reverse in stocks). Weights are rank minus the average rank,
scaled to $1 long and $1 short (their eq. 1).

The universe at each month-end is the S&P 500 on that day, kept only where
the store has a close on the day, the stored prices belong to the company
that was the member (identity.Map), and one share class per company.
Positions are bought at the next open and sold at the open after the next
month-end (marketdata.hold).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

import identity
import scorecard
from marketdata import growth, hold, load, month_ends, schedule

LOOKBACK = 12   # months back to the start of the signal
SKIP = 1        # latest months left out of it


def rank_weights(signal: dict[str, float]) -> dict[str, float]:
    """Rank minus the average rank (ties share a rank), scaled so the
    longs sum to +1 and the shorts to -1 (VME eq. 1)."""
    if len(signal) < 2:
        return {}
    s = pd.Series(signal)
    centred = s.rank() - s.rank().mean()
    total = centred.abs().sum()
    if total == 0:
        return {}
    return (2 * centred / total).to_dict()


def universe(data: dict, d: pd.Timestamp, members: list[str], names) -> list[str]:
    """The members, as store symbols, that the book may hold at d."""
    close, volume = data["close"], data["volume"]
    day = d.date()
    owners, dollars = {}, {}
    for t in members:
        s = scorecard.sec_ticker(t)
        if s not in close.columns or np.isnan(close.at[d, s]):
            continue
        if not names.prices_belong(s, day):
            continue
        owners[s] = names.owner(s, day)
        dollars[s] = float(close.at[d, s] * (volume.at[d, s] if not np.isnan(volume.at[d, s]) else 0.0))
    return identity.dedupe(owners, dollars)


def decide(data: dict, index: pd.DataFrame, ends: list[pd.Timestamp], i: int,
           members: list[str], names) -> dict[str, float]:
    """symbol -> weight at month-end ends[i], from total returns between
    ends[i - LOOKBACK] and ends[i - SKIP]: data up to ends[i] only."""
    d, start, stop = ends[i], ends[i - LOOKBACK], ends[i - SKIP]
    signal = {}
    for s in universe(data, d, members, names):
        g0, g1 = index.at[start, s], index.at[stop, s]
        if not (np.isnan(g0) or np.isnan(g1)):
            signal[s] = g1 / g0 - 1
    return rank_weights(signal)


def book(data: dict, members: Callable[[str], list[str]], names) -> pd.DataFrame:
    """One row per holding month: the long-short return, the names held,
    and how many members there were. A name with no open to buy at earns
    nothing that month (its weight sits in cash)."""
    index = growth(data["close"], data["dividend"])
    days = data["close"].index
    ends = month_ends(days)
    rows = []
    for i in range(LOOKBACK, len(ends)):
        sched = schedule(days, ends, i)
        if sched is None:
            break
        entry, exit_, month = sched
        d = ends[i]
        today = members(d.date().isoformat())
        w = decide(data, index, ends, i, today, names)
        if not w:
            continue
        ret = np.nan                       # the live month: decided, not yet earned
        if exit_ is not None:
            r = {s: hold(data, s, entry, exit_) for s in w}
            ret = float(sum(w[s] * r[s] for s in w if not np.isnan(r[s])))
        rows.append({"decided": d.date().isoformat(), "month": month, "momentum": ret,
                     "n": len(w), "members": len(today), "positions": w})
    return pd.DataFrame(rows)


def run(known_by: str | None = None) -> pd.DataFrame:
    """The book over every S&P member the store has prices for."""
    lists = scorecard.membership()
    ever = sorted({scorecard.sec_ticker(t) for ts in lists["tickers"] for t in ts})
    data = load(ever, known_by)
    names = identity.Map(identity.history())

    def members(day: str) -> list[str]:
        known = lists[lists["date"] <= pd.Timestamp(day)]
        return list(known.iloc[-1]["tickers"]) if len(known) else []

    return book(data, members, names)
