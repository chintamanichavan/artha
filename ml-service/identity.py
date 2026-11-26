"""Which company a ticker meant on a given day.

Index member lists and the price store are keyed by ticker, but tickers
move between companies. Two kinds of error follow:

- A ticker reused by another company. The store holds the current owner's
  price history under the old ticker, so an old member gets someone else's
  prices: in 2006, WM was Washington Mutual, but the stored WM prices are
  Waste Management's (then filing as WMI).
- Two share classes of one company (GOOG and GOOGL) counted as two firms.

The dated map comes from Form 4 filings, where every issuer states its own
ticker (2006 on). A change of filer with no other ticker in between (a new
holding company, as Cigna and Disney did) keeps the price history: it is the
same business under a new legal entity.

Measured on S&P members each 30 June (Nov 2026 store): the check drops 7-10
priced names a year in 2006-2010 and 0-2 from 2016. Checked by hand against
2006 prices, it is right on WM (Waste Management's prices) and WEN (Triarc's),
and wrong on MRK, MSI and PTC: the member list sometimes names a past member
by its later ticker, so the earlier holder of that ticker was not the member.
Dropping a real company costs a little coverage; keeping another company's
prices corrupts returns, so the check errs toward dropping.
"""

import datetime as dt
import re

import numpy as np
import pandas as pd

import filers

HISTORY = filers.ROOT / "ticker_history.parquet"
BACK_DAYS = 180   # filings in the six months before the day name the owner
AHEAD_DAYS = 365  # before the 2006 data starts, look up to a year ahead


def key(ticker: str) -> str:
    """Tickers compared without punctuation: BRK.B, BRK-B and BRKB match."""
    return re.sub("[^A-Z0-9]", "", ticker.upper())


def history(rebuild: bool = False) -> pd.DataFrame:
    """cik, key, filed: the ticker each issuer gave on each Form 4, cached."""
    if HISTORY.exists() and not rebuild:
        return pd.read_parquet(HISTORY)
    import shorts  # reads the Form 4 zips; slow, so only on a rebuild

    h = shorts.tickers()
    h = pd.DataFrame({"cik": h["cik"].astype(int), "key": h["ticker"].map(key),
                      "filed": h["filed"]}).drop_duplicates()
    h = h.sort_values("filed").reset_index(drop=True)
    h.to_parquet(HISTORY)
    return h


class Map:
    """Lookups over a ticker history, indexed once."""

    def __init__(self, hist: pd.DataFrame):
        hist = hist.sort_values("filed")
        self._by_key = {k: (g["filed"].to_numpy(), g["cik"].to_numpy())
                        for k, g in hist.groupby("key")}
        self._by_cik = {c: (g["filed"].to_numpy(), g["key"].to_numpy())
                        for c, g in hist.groupby("cik")}
        # The store's prices are each ticker's current owner's history; the
        # newest filings are the best record of who that owner is.
        self.last = hist["filed"].max().date()

    def owner(self, ticker: str, day: dt.date) -> int | None:
        """The issuer that filed most often under the ticker in the BACK_DAYS
        up to day, else in the AHEAD_DAYS after it, else None. Most often,
        not last: a stray filing by another issuer must not take the ticker."""
        found = self._by_key.get(key(ticker))
        if found is None:
            return None
        dates, ciks = found
        d = np.datetime64(day, "ns")
        back = ciks[(dates > d - np.timedelta64(BACK_DAYS, "D")) & (dates <= d)]
        if not len(back):
            back = ciks[(dates > d) & (dates <= d + np.timedelta64(AHEAD_DAYS, "D"))]
        if not len(back):
            return None
        values, counts = np.unique(back, return_counts=True)
        return int(values[np.argmax(counts)])

    def other_ticker(self, cik: int, ticker: str, day: dt.date) -> bool:
        """Whether the issuer filed under some other ticker near day."""
        found = self._by_cik.get(cik)
        if found is None:
            return False
        dates, keys = found
        d = np.datetime64(day, "ns")
        near = (dates > d - np.timedelta64(BACK_DAYS, "D")) & (dates <= d + np.timedelta64(AHEAD_DAYS, "D"))
        return bool(np.any(near & (keys != key(ticker))))

    def prices_belong(self, ticker: str, day: dt.date) -> bool:
        """Whether the store's prices for ticker, which are the current
        owner's history, are the same company that held the ticker on day.
        False only when the current owner was trading under another ticker
        then. The current owner is read at the newest filing date."""
        now = self.owner(ticker, self.last)
        then = self.owner(ticker, day)
        if now is None or then is None or now == then:
            return True
        return not self.other_ticker(now, ticker, day)


def dedupe(owners: dict[str, int | None], volume: dict[str, float]) -> list[str]:
    """One ticker per company: where share classes share an owner, keep the
    one that traded the most. Tickers with no known owner are all kept."""
    best: dict[int, str] = {}
    keep = []
    for t, cik in owners.items():
        if cik is None:
            keep.append(t)
        elif cik not in best or volume.get(t, 0.0) > volume.get(best[cik], 0.0):
            best[cik] = t
    return sorted(keep + list(best.values()))
