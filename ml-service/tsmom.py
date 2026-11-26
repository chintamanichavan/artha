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

import duckdb
import numpy as np
import pandas as pd

import pit_ingest
import pricer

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


# ── Data ────────────────────────────────────────────────────────────────────

def load(symbols: list[str], known_by: str | None = None) -> dict[str, pd.DataFrame]:
    """Daily open, close and dividend (date x symbol), one row per day from
    the latest download known by `known_by`, and the daily T-bill rate."""
    conn = duckdb.connect()
    for table in ("prices_eod", "corporate_actions", "macro"):
        pricer._store(conn, table)
    marks = ",".join("?" * len(symbols))
    cutoff = known_by or "9999-12-31"
    px = conn.execute(f"""
        SELECT symbol, date, open, close FROM (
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
        "dividend": (dv.pivot(index="date", columns="symbol", values="value")
                     .reindex(index=close.index, columns=close.columns).fillna(0.0)),
        "tbill": tb.set_index("date")["value"].sort_index() / 100,
    }


# ── The maths ───────────────────────────────────────────────────────────────

def daily_returns(close: pd.DataFrame, dividend: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close total return, the dividend counted on its ex-date."""
    return (close + dividend) / close.shift(1) - 1


def volatility(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualised ex-ante volatility on each day (MOP eq. 1): the EWMA of
    squared deviations from the EWMA mean, delta/(1-delta) = COM."""
    return np.sqrt(DAYS * returns.ewm(com=COM, min_periods=COM).var(bias=True))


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


def decide(data: dict[str, pd.DataFrame], past: pd.Timestamp, d: pd.Timestamp,
           cap: float = CAP) -> dict[str, float]:
    """symbol -> position at month-end d, as a multiple of the book: the sign
    of the excess total return from past to d, sized to TARGET volatility
    and capped. Uses closes, dividends and T-bills up to d only."""
    close, div = data["close"].loc[:d], data["dividend"].loc[:d]
    daily = daily_returns(close, div)
    sigma = volatility(daily).iloc[-1]
    growth = (1 + daily.fillna(0)).cumprod().where(close.notna())  # total-return index
    rf = cash(data["tbill"], past, d)
    out = {}
    for s in close.columns:
        g0, g1, v = growth.at[past, s], growth.at[d, s], sigma[s]
        if np.isnan(g0) or np.isnan(g1) or np.isnan(v) or v <= 0:
            continue
        out[s] = float(np.sign(g1 / g0 - 1 - rf) * min(TARGET / v, cap))
    return out


def hold(data: dict[str, pd.DataFrame], s: str, entry: pd.Timestamp,
         exit_: pd.Timestamp) -> float:
    """Total return of buying s at the open of entry and selling at the open
    of exit_: the price change plus dividends with ex-dates in (entry, exit_]
    (an owner at the close before the ex-date is paid)."""
    opn, div = data["open"][s], data["dividend"][s]
    paid = div[(div.index > entry) & (div.index <= exit_)].sum()
    return float((opn[exit_] + paid) / opn[entry] - 1)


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
    for i in range(LOOKBACK, len(ends) - 1):
        d, past, nxt = ends[i], ends[i - LOOKBACK], ends[i + 1]
        after_d, after_nxt = days[days > d], days[days > nxt]
        if not len(after_d) or not len(after_nxt):
            break
        entry, exit_ = after_d[0], after_nxt[0]
        rf = cash(data["tbill"], entry, exit_)
        weights = decide(data, past, d, cap)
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
        row = {"decided": d.date().isoformat(), "month": nxt.strftime("%Y%m"),
               "tsmom": float(np.mean(list(held.values()))), "n": len(held),
               "gross": float(np.mean([abs(weights[s]) for s in held]))}
        for c, rs in by_class.items():
            row[f"tsmom_{c}"] = float(np.mean(rs)) if rs else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run(known_by: str | None = None, cap: float = CAP) -> pd.DataFrame:
    return book(load(list(pit_ingest.TREND_ETFS), known_by), cap)
