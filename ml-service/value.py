"""Value: book-to-price on S&P 500 stocks, with today's price.

After Asness and Frazzini, "The Devil in HML's Details" (Journal of Portfolio
Management, 2013): book equity from the latest filing, over market value at
the decision day's close. The standard Fama-French measure uses a price six
to eighteen months old; the current price makes value more opposed to
momentum, which helps the two together.

Book equity is StockholdersEquity (excluding minority interests), the
balance sheet of the latest period filed BEFORE the decision day, at the
value first filed for that period. Negative book equity is left out. Market
value is the day's close times the latest filed share count, carried into
today's split units (pricer.market_values, read as of the day before).

Weights are rank minus the average rank, $1 long and $1 short. Universe,
fills and delistings are as for momentum.

Gate (fixed before the first run, 2026-11-25): monthly correlation of at
least 0.7 with AQR's US HML Devil. First run: 0.76 over 2009-05 to 2026-08;
0.89 from 2010-07, once filings cover at least 160 names (before that, as
few as 2); 0.91 from 2016.
"""

from collections.abc import Callable

import duckdb
import numpy as np
import pandas as pd

import identity
import momentum
import pricer
import scorecard
from marketdata import hold, load, month_ends, schedule

TAG = "StockholdersEquity"


def equity_filings(known_by: str | None = None) -> pd.DataFrame:
    """symbol, period_end, filed_at, value: each period's book equity at the
    value first filed for it. Symbols in the price store's spelling."""
    conn = duckdb.connect()
    pricer._store(conn, "fundamentals")
    df = conn.execute("""
        SELECT symbol, period_end, filed_at, value FROM (
          SELECT *, ROW_NUMBER() OVER (
            PARTITION BY symbol, period_end ORDER BY filed_at, ingested_at, value) rn
          FROM fundamentals WHERE tag = ? AND ingested_at <= CAST(? AS TIMESTAMPTZ))
        WHERE rn = 1""", [TAG, known_by or "9999-12-31"]).df()
    df["symbol"] = df["symbol"].map(scorecard.sec_ticker)
    return (df.sort_values(["symbol", "period_end", "filed_at"])
              .drop_duplicates(["symbol", "period_end"]).reset_index(drop=True))


def book_equity(filings: pd.DataFrame, d: pd.Timestamp) -> dict[str, float]:
    """symbol -> book equity of the latest period filed before d."""
    known = filings[filings["filed_at"] < d]
    latest = known.sort_values(["period_end", "filed_at"]).groupby("symbol").tail(1)
    return dict(zip(latest["symbol"], latest["value"]))


def decide(data: dict, d: pd.Timestamp, members: list[str], names, filings: pd.DataFrame,
           shares: Callable[[str, list[str]], dict]) -> dict[str, float]:
    """symbol -> weight at d: rank weights on book-to-price, data up to d."""
    held = momentum.universe(data, d, members, names)
    be = book_equity(filings, d)
    held = [s for s in held if be.get(s, 0) > 0]
    before = (d - pd.Timedelta(days=1)).date().isoformat()
    counts = shares(before, held)
    signal = {}
    for s in held:
        n = counts.get(s, {}).get("shares")
        price = data["close"].at[d, s]
        if n and n > 0 and not np.isnan(price):
            signal[s] = be[s] / (price * n)
    return momentum.rank_weights(signal)


def book(data: dict, members: Callable[[str], list[str]], names, filings: pd.DataFrame,
         shares: Callable[[str, list[str]], dict]) -> pd.DataFrame:
    """One row per holding month: the long-short return and how many names."""
    days = data["close"].index
    ends = month_ends(days)
    rows = []
    for i in range(len(ends)):
        sched = schedule(days, ends, i)
        if sched is None:
            break
        entry, exit_, month = sched
        d = ends[i]
        today = members(d.date().isoformat())
        w = decide(data, d, today, names, filings, shares)
        if not w:
            continue
        ret = np.nan                       # the live month: decided, not yet earned
        if exit_ is not None:
            r = {s: hold(data, s, entry, exit_) for s in w}
            ret = float(sum(w[s] * r[s] for s in w if not np.isnan(r[s])))
        rows.append({"decided": d.date().isoformat(), "month": month, "value": ret,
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

    def shares(day: str, symbols: list[str]) -> dict:
        return pricer.market_values(day, symbols, known_by) if symbols else {}

    return book(data, members, names, equity_filings(known_by), shares)
