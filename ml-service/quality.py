"""Quality-lite: profitability plus safety on S&P 500 stocks.

After Asness, Frazzini and Pedersen, "Quality Minus Junk", Review of
Accounting Studies 24 (2019) 34-112, cut down to what Artha's filings hold.
Each measure becomes the z-score of its cross-sectional rank; a component is
the z-score of its measures' average (their eq. 3-6):

    Profitability = z(z_roe + z_roa + z_cfoa + z_gpoa + z_gmar + z_acc)
    Safety        = z(z_lowbeta + z_lowlev + z_altman)
    Quality       = z(Profitability + Safety)

Left out: growth (needs five years of filings) and earnings volatility
(needs sixty quarters); the O-score (inputs missing). Accruals are
(net income - operating cash flow) / assets, Sloan's cash-flow measure, as
depreciation is not stored. Leverage is liabilities / assets. A company's
component averages the measures it reports; profitability needs at least two,
safety at least one.

Figures are the latest fiscal year filed before the decision day
(scorecard.annual, first-filed values). Weights are rank minus the average
rank on quality, $1 long and $1 short. Universe, fills and delistings are as
for momentum; beta as for bab.

Gate (fixed before the first run, 2026-11-25): monthly correlation of at
least 0.5 with AQR's US QMJ. First run: 0.43 over 2009-10 to 2026-08 (0.49
from 2010-07, 0.42 from 2016); Sharpe 0.08 against QMJ's 0.27. Missed, so
quality stays out of the book.

Diagnosis (2026-11-25): not market exposure (beta -0.27 against QMJ's -0.36;
the market-neutral parts correlate only 0.35). Partly the universe: QMJ is
half small companies. Against AQR's big-company QMJ (Big Large minus Big Low
of its six size-by-quality portfolios) the correlation is 0.57 from 2010-07,
against the small half 0.33. The rest is likely the thin measure set (no
growth, payout or earnings stability) and rank rather than value weighting.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

import bab
import identity
import momentum
import scorecard
from marketdata import hold, load, month_ends

PROFIT = ("roe", "roa", "cfoa", "gpoa", "gmar", "acc")
SAFETY = ("lowbeta", "lowlev", "altman")
MIN_PROFIT, MIN_SAFETY = 2, 1


def zscore(x: pd.Series) -> pd.Series:
    """The z-score of each value's rank among the non-missing values."""
    r = x.rank()
    sd = r.std()
    return (r - r.mean()) / sd if sd and sd > 0 else r * np.nan


def measures(last: pd.DataFrame, beta: dict[str, float]) -> pd.DataFrame:
    """One row per company (indexed by symbol), one column per measure,
    each signed so that higher is better quality."""
    def ratio(num, den, positive_den=True):
        den = last[den].where(last[den] > 0) if positive_den else last[den]
        return last[num] / den

    out = pd.DataFrame(index=last.index)
    out["roe"] = ratio("net_income", "equity")
    out["roa"] = ratio("net_income", "assets")
    out["cfoa"] = ratio("operating_cash", "assets")
    out["gpoa"] = ratio("gross_profit", "assets")
    out["gmar"] = ratio("gross_profit", "revenue")
    out["acc"] = -(last["net_income"] - last["operating_cash"]) / last["assets"].where(last["assets"] > 0)
    out["lowbeta"] = -pd.Series(beta).reindex(out.index)
    out["lowlev"] = -ratio("liabilities", "assets")
    out["altman"] = [scorecard.altman_z2(row) for _, row in last.iterrows()]
    return out.astype(float)


def score(m: pd.DataFrame) -> pd.Series:
    """Quality per company (eq. 3-6), NaN where a component is too thin."""
    z = m.apply(zscore)
    prof = z[list(PROFIT)].mean(axis=1).where(z[list(PROFIT)].notna().sum(axis=1) >= MIN_PROFIT)
    safe = z[list(SAFETY)].mean(axis=1).where(z[list(SAFETY)].notna().sum(axis=1) >= MIN_SAFETY)
    return zscore(zscore(prof) + zscore(safe)).dropna()


def latest_year(annual: pd.DataFrame) -> pd.DataFrame:
    """Each company's latest fiscal year, symbols in the price store's
    spelling; where one company appears under two spellings (BRK.B and
    BRK-B), their figures are merged."""
    if annual.empty:
        return pd.DataFrame()
    a = annual.assign(ticker=annual["ticker"].map(scorecard.sec_ticker))
    a = a.groupby(["ticker", "year_end"]).first().reset_index()
    return a.sort_values("year_end").groupby("ticker").tail(1).set_index("ticker")


def decide(data: dict, logret: pd.DataFrame, d: pd.Timestamp, members: list[str], names,
           figures: Callable[[str, list[str]], pd.DataFrame]) -> dict[str, float]:
    """symbol -> weight at d: rank weights on quality, data up to d."""
    held = [s for s in momentum.universe(data, d, members, names) if s != bab.MARKET]
    before = (d - pd.Timedelta(days=1)).date().isoformat()
    last = latest_year(figures(before, held))
    if last.empty:
        return {}
    last = last.loc[last.index.intersection(held)]
    q = score(measures(last, bab.betas(logret, d, list(last.index))))
    return momentum.rank_weights(q.to_dict())


def book(data: dict, members: Callable[[str], list[str]], names,
         figures: Callable[[str, list[str]], pd.DataFrame]) -> pd.DataFrame:
    """One row per holding month: the long-short return and how many names."""
    logret = bab.log_returns(data)
    days = data["close"].index
    ends = month_ends(days)
    rows = []
    for i in range(len(ends) - 1):
        d, nxt = ends[i], ends[i + 1]
        after_d, after_nxt = days[days > d], days[days > nxt]
        if not len(after_d) or not len(after_nxt):
            break
        entry, exit_ = after_d[0], after_nxt[0]
        today = members(d.date().isoformat())
        w = decide(data, logret, d, today, names, figures)
        if not w:
            continue
        r = {s: hold(data, s, entry, exit_) for s in w}
        rows.append({"decided": d.date().isoformat(), "month": nxt.strftime("%Y%m"),
                     "quality": float(sum(w[s] * r[s] for s in w if not np.isnan(r[s]))),
                     "n": len(w), "members": len(today)})
    return pd.DataFrame(rows)


def run(known_by: str | None = None) -> pd.DataFrame:
    """The book over every S&P member the store has prices for."""
    import duckdb

    import pricer

    lists = scorecard.membership()
    ever = sorted({scorecard.sec_ticker(t) for ts in lists["tickers"] for t in ts} | {bab.MARKET})
    data = load(ever, known_by)
    names = identity.Map(identity.history())
    conn = duckdb.connect()
    pricer._store(conn, "fundamentals")

    def members(day: str) -> list[str]:
        known = lists[lists["date"] <= pd.Timestamp(day)]
        return list(known.iloc[-1]["tickers"]) if len(known) else []

    def figures(day: str, symbols: list[str]) -> pd.DataFrame:
        spellings = symbols + [s.replace("-", ".") for s in symbols if "-" in s]
        return scorecard.annual(conn, day, spellings, known_by)

    return book(data, members, names, figures)
