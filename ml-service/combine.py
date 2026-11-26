"""The factor book: the styles that passed their gates, held at equal risk.

Weights. Each month, every style with 36 months of its own returns gets a
weight in proportion to one over its volatility over those months (as in
Value and Momentum Everywhere and Carry). The whole book is then scaled to
TARGET expected volatility, using the styles' covariance over the same 36
months, with total gross exposure capped at GROSS_CAP. No style timing.

Netting. A name's position is the sum over styles of (book scale x style
weight x the style's position in it), so a stock bought by value and sold by
momentum trades only the difference.

Costs, charged on each month's trades (Frazzini, Israel and Moskowitz;
Toth et al.): half the spread plus square-root impact,

    cost = |trade| x (half_spread + Y x daily_vol x sqrt(|trade $| / daily $ volume))

reported for a $100k and a $10M book. Financing: long positions pay the
T-bill rate plus LONG_SPREAD, shorts pay BORROW_FEE (the style returns are
already over the T-bill). Dividends owed on shorts are in the style returns.

Every return here is in excess of the T-bill: the capital itself earns it.

First run (settings fixed beforehand, 2026-11-25): trend, momentum and value,
2009-02 to 2026-10. Before costs +1.5% a year over the T-bill, volatility
10.3%, Sharpe 0.14, worst fall 34%. After costs at $100k: -0.8% a year,
Sharpe -0.08, worst fall 48%. Trading cost only 0.2% a year ($100k) to 0.55%
($10M); financing 2.1% a year is the big charge. It assumes every long
dollar is borrowed at T-bill + 1%, which overstates it for a book whose own
capital funds part of the longs: a conservative choice, kept as fixed.
"""

import numpy as np
import pandas as pd

LOOKBACK = 36            # months of a style's returns before it joins, and for risk
TARGET = 0.10            # expected annual volatility of the book
GROSS_CAP = 5.0          # most total long + short exposure, times capital
Y = 1.0                  # square-root impact coefficient
HALF_SPREAD = {"stock": 0.0002, "etf": 0.0001}
LONG_SPREAD = 0.01       # a year, over the T-bill, on long dollars
BORROW_FEE = 0.005       # a year, on short dollars
VOL_DAYS, ADV_DAYS = 60, 20
SIZES = (100_000, 10_000_000)


def style_weights(window: pd.DataFrame) -> dict[str, float]:
    """Inverse-volatility weights, summing to 1, for the styles with a full
    window of returns."""
    full = [c for c in window.columns if window[c].notna().sum() >= LOOKBACK]
    inv = {c: 1 / window[c].std() for c in full if window[c].std() > 0}
    total = sum(inv.values())
    return {c: v / total for c, v in inv.items()}


def scale(window: pd.DataFrame, w: dict[str, float], gross: dict[str, float]) -> float:
    """Leverage that puts the book at TARGET expected volatility, cut back
    so that total gross exposure stays within GROSS_CAP. `gross` is each
    style's gross exposure per $1 of its capital."""
    names = list(w)
    cov = window[names].cov().to_numpy() * 12
    v = np.array([w[n] for n in names])
    vol = float(np.sqrt(v @ cov @ v))
    lev = TARGET / vol if vol > 0 else 0.0
    exposure = sum(w[n] * gross[n] for n in names)
    return min(lev, GROSS_CAP / exposure) if exposure > 0 else lev


def net(positions: dict[str, dict[str, float]], w: dict[str, float], lev: float) -> dict[str, float]:
    """symbol -> position as a fraction of capital, netted across styles."""
    out: dict[str, float] = {}
    for style, weight in w.items():
        for s, x in positions.get(style, {}).items():
            out[s] = out.get(s, 0.0) + lev * weight * x
    return out


def trade_cost(change: dict[str, float], size: float, vol: dict[str, float],
               adv: dict[str, float], etfs: set[str]) -> float:
    """Cost of a month's trades as a fraction of capital."""
    cost = 0.0
    for s, dx in change.items():
        if dx == 0:
            continue
        spread = HALF_SPREAD["etf" if s in etfs else "stock"]
        dollars, volume = abs(dx) * size, adv.get(s, np.nan)
        impact = (Y * vol.get(s, np.nan) * np.sqrt(dollars / volume)
                  if volume and volume > 0 and not np.isnan(volume) else np.nan)
        if np.isnan(impact):
            impact = 0.01   # no volume or volatility on record: assume 1%
        cost += abs(dx) * (spread + impact)
    return cost


def book(styles: dict[str, pd.DataFrame], vol: dict, adv: dict, etfs: set[str],
         sizes: tuple = SIZES) -> pd.DataFrame:
    """One row per month: which styles held, the scale, exposures, turnover,
    the gross return, financing, and for each book size its costs and net
    return. `styles` maps a name to its book (month, return column named
    like the style, positions); `vol` and `adv` map a decision date to
    {symbol: daily volatility} and {symbol: average daily dollar volume}."""
    ret = pd.DataFrame({n: b.set_index("month")[n] for n, b in styles.items()}).sort_index()
    pos = {n: b.set_index("month")["positions"] for n, b in styles.items()}
    decided = pd.concat([b.set_index("month")["decided"] for b in styles.values()], axis=1).min(axis=1)
    gross = {n: pos[n].map(lambda p: sum(abs(x) for x in p.values())) for n in styles}
    before: dict[str, float] = {}
    rows = []
    for i, month in enumerate(ret.index):
        # The 36 earned months before this one; the month just before the
        # live one is decided but not yet earned, so it is left out.
        window = ret.iloc[:i].dropna(how="all").tail(LOOKBACK)
        w = style_weights(window)
        w = {n: v for n, v in w.items() if isinstance(pos[n].get(month), dict)}  # held this month
        if not w:
            continue
        total = sum(w.values())
        w = {n: v / total for n, v in w.items()}
        g = {n: gross[n][month] for n in w}
        held = {n: pos[n][month] for n in w}
        lev = scale(window, w, g)
        x = net(held, w, lev)
        change = {s: x.get(s, 0.0) - before.get(s, 0.0) for s in set(x) | set(before)}
        long, short = sum(v for v in x.values() if v > 0), -sum(v for v in x.values() if v < 0)
        gross_ret = lev * sum(w[n] * ret.at[month, n] for n in w)
        financing = (LONG_SPREAD * long + BORROW_FEE * short) / 12
        day = decided[month]
        row = {"month": month, "decided": day, "styles": "+".join(sorted(w)), "leverage": lev,
               "long": long, "short": short, "turnover": sum(abs(v) for v in change.values()),
               "gross_return": gross_ret, "financing": financing,
               "weights": dict(w), "positions": x}
        for size in sizes:
            c = trade_cost(change, size, vol.get(day, {}), adv.get(day, {}), etfs)
            row[f"cost_{size}"] = c
            row[f"net_{size}"] = gross_ret - financing - c
        rows.append(row)
        before = x
    return pd.DataFrame(rows)


def stats(r: pd.Series) -> dict:
    """Annual return, volatility, Sharpe and worst fall of monthly returns."""
    r = r.dropna()
    wealth = (1 + r).cumprod()
    return {"months": len(r), "return": float(r.mean() * 12), "vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(12)) if r.std() > 0 else np.nan,
            "worst_fall": float((wealth / wealth.cummax() - 1).min())}


def inputs(symbols: list[str], days: list[str], known_by: str | None = None) -> tuple[dict, dict]:
    """Daily volatility and average daily dollar volume of each symbol on
    each decision day, from data up to that day."""
    from marketdata import daily_returns, load

    data = load(symbols, known_by)
    r = daily_returns(data["close"], data["dividend"])
    sd = r.rolling(VOL_DAYS, min_periods=20).std()
    dollars = (data["close"] * data["volume"]).rolling(ADV_DAYS, min_periods=5).mean()
    vol, adv = {}, {}
    for day in days:
        t = pd.Timestamp(day)
        if t in sd.index:
            vol[day] = sd.loc[t].dropna().to_dict()
            adv[day] = dollars.loc[t].dropna().to_dict()
    return vol, adv


def styles(known_by: str | None = None) -> dict[str, pd.DataFrame]:
    """The books of the styles that passed their gates."""
    import momentum
    import tsmom
    import value

    return {"tsmom": tsmom.run(known_by), "momentum": momentum.run(known_by), "value": value.run(known_by)}


def run(known_by: str | None = None, books: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The book over the styles that passed their gates."""
    import pit_ingest

    books = books or styles(known_by)
    symbols = sorted({s for b in books.values() for p in b["positions"] for s in p})
    days = sorted({d for b in books.values() for d in b["decided"]})
    vol, adv = inputs(symbols, days, known_by)
    return book(books, vol, adv, set(pit_ingest.TREND_ETFS))
