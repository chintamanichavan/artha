"""Daily prices, dividends and the T-bill rate, and the arithmetic of
holding a position from one open to another. Shared by the factor book's
styles (tsmom, momentum, ...).
"""

import duckdb
import numpy as np
import pandas as pd

import pricer


def load(symbols: list[str], known_by: str | None = None) -> dict:
    """Daily open, close, volume and dividend (date x symbol), one row per day
    from the latest download known by `known_by`, and the daily T-bill rate
    (a fraction a year)."""
    conn = duckdb.connect()
    for table in ("prices_eod", "corporate_actions", "macro"):
        pricer._store(conn, table)
    marks = ",".join("?" * len(symbols))
    cutoff = known_by or "9999-12-31"
    px = conn.execute(f"""
        SELECT symbol, date, open, close, volume FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol, date ORDER BY ingested_at DESC) rn
          FROM prices_eod WHERE symbol IN ({marks}) AND ingested_at <= CAST(? AS TIMESTAMPTZ))
        WHERE rn = 1""", [*symbols, cutoff]).df()
    dv = conn.execute(f"""
        SELECT symbol, date, value FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol, date ORDER BY ingested_at DESC) rn
          FROM corporate_actions WHERE kind = 'dividend' AND symbol IN ({marks})
            AND ingested_at <= CAST(? AS TIMESTAMPTZ))
        WHERE rn = 1""", [*symbols, cutoff]).df()
    tb = conn.execute("""
        SELECT date, value FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY date ORDER BY ingested_at DESC) rn
          FROM macro WHERE series = 'DTB4WK' AND ingested_at <= CAST(? AS TIMESTAMPTZ))
        WHERE rn = 1""", [cutoff]).df()
    close = px.pivot(index="date", columns="symbol", values="close").sort_index()
    return {
        "open": px.pivot(index="date", columns="symbol", values="open").reindex_like(close),
        "close": close,
        "volume": px.pivot(index="date", columns="symbol", values="volume").reindex_like(close),
        "dividend": (dv.pivot(index="date", columns="symbol", values="value")
                     .reindex(index=close.index, columns=close.columns).fillna(0.0)),
        "tbill": tb.set_index("date")["value"].sort_index() / 100,
    }


def daily_returns(close: pd.DataFrame, dividend: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close total return, the dividend counted on its ex-date."""
    return (close + dividend) / close.shift(1) - 1


def growth(close: pd.DataFrame, dividend: pd.DataFrame) -> pd.DataFrame:
    """Total-return index: what 1 invested at the start has grown to, on
    days with a close. Each value uses data up to its own day only."""
    return (1 + daily_returns(close, dividend).fillna(0)).cumprod().where(close.notna())


def cash(tbill: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """The T-bill return from start to end: the average annual rate over
    the span times its length in years."""
    rate = tbill[(tbill.index > start) & (tbill.index <= end)].mean()
    if np.isnan(rate):
        rate = tbill[tbill.index <= end].iloc[-1] if (tbill.index <= end).any() else 0.0
    return float(rate) * (end - start).days / 365


def month_ends(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """The last trading day of each month in the index."""
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).max())


def hold(data: dict, s: str, entry: pd.Timestamp, exit_: pd.Timestamp) -> float:
    """Total return of buying s at the open of entry and selling at the open
    of exit_: the price change plus dividends with ex-dates in (entry, exit_]
    (an owner at the close before the ex-date is paid). A name that stopped
    trading before exit_ is sold at its last close, as tracker.py does.
    NaN when there is no open to buy at."""
    opn, close, div = data["open"][s], data["close"][s], data["dividend"][s]
    start = opn.get(entry, np.nan)
    if np.isnan(start):
        return np.nan
    end = opn.get(exit_, np.nan)
    if np.isnan(end):
        last = close[(close.index >= entry) & (close.index <= exit_)].dropna()
        if last.empty:
            return np.nan
        end = last.iloc[-1]
    paid = div[(div.index > entry) & (div.index <= exit_)].sum()
    return float((end + paid) / start - 1)


def is_month_end(d: pd.Timestamp) -> bool:
    """Whether d is the last business day of its calendar month."""
    return d == pd.offsets.BMonthEnd().rollforward(d)


def schedule(days: pd.DatetimeIndex, ends: list[pd.Timestamp], i: int):
    """(entry, exit, month) for the decision at month-end ends[i]: bought at
    the open of the next trading day, sold at the open after the next
    month-end, earning month `month` (YYYYMM). Entry and exit are None while
    those days have not come yet: the live month. None when ends[i] is the
    last day of the data but not the end of its month (a month in progress)."""
    d = ends[i]
    if i == len(ends) - 1 and not is_month_end(d):
        return None
    after_d = days[days > d]
    entry = after_d[0] if len(after_d) else None
    exit_ = None
    if i + 1 < len(ends):
        after_nxt = days[days > ends[i + 1]]
        exit_ = after_nxt[0] if len(after_nxt) else None
    return entry, exit_, (d + pd.offsets.MonthBegin(1)).strftime("%Y%m")
