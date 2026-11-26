"""Which company a ticker meant on a day, from a small made-up filing history."""

import datetime as dt

import pandas as pd

import identity

D = dt.date


def _hist(rows):
    return pd.DataFrame([{"cik": c, "key": identity.key(t), "filed": pd.Timestamp(f)}
                         for c, t, f in rows])


def test_key_ignores_punctuation():
    assert identity.key("BRK.B") == identity.key("brk-b") == identity.key("BRKB") == "BRKB"


def test_owner_is_the_most_frequent_filer_in_the_window():
    m = identity.Map(_hist([
        (1, "COO", "2020-01-10"), (1, "COO", "2020-03-10"), (1, "COO", "2020-05-10"),
        (9, "COO", "2020-06-01"),  # one stray filing by another issuer
    ]))
    assert m.owner("COO", D(2020, 6, 30)) == 1


def test_owner_looks_ahead_only_when_nothing_is_behind():
    m = identity.Map(_hist([(1, "AAA", "2006-03-01")]))
    assert m.owner("AAA", D(2005, 6, 30)) == 1          # before the data starts
    assert m.owner("AAA", D(2004, 1, 1)) is None         # more than a year ahead
    assert m.owner("ZZZ", D(2006, 6, 30)) is None        # never filed


def test_reused_ticker_does_not_carry_the_new_owners_prices():
    """WM: Washington Mutual (1) until 2008; Waste Management (2) filed as
    WMI then and as WM after. The stored WM prices are Waste Management's."""
    m = identity.Map(_hist([
        (1, "WM", "2006-02-01"), (1, "WM", "2006-05-01"),
        (2, "WMI", "2006-03-01"), (2, "WM", "2009-01-01"), (2, "WM", "2026-03-01"),
    ]))
    assert not m.prices_belong("WM", D(2006, 6, 30))
    assert m.prices_belong("WM", D(2010, 6, 30))


def test_new_holding_company_keeps_the_price_history():
    """CI: the old filer (1) hands the ticker to a new holding company (2)
    that never used another ticker. Same business, same prices."""
    m = identity.Map(_hist([
        (1, "CI", "2010-02-01"), (1, "CI", "2018-11-01"),
        (2, "CI", "2018-12-21"), (2, "CI", "2026-03-01"),
    ]))
    assert m.prices_belong("CI", D(2010, 6, 30))


def test_unknown_tickers_are_trusted():
    m = identity.Map(_hist([(1, "AAA", "2026-03-01")]))
    assert m.prices_belong("ZZZ", D(2010, 6, 30))


def test_dedupe_keeps_the_most_traded_share_class():
    owners = {"GOOG": 7, "GOOGL": 7, "AAPL": 3, "NEW": None}
    volume = {"GOOG": 1.0, "GOOGL": 2.0, "AAPL": 5.0}
    assert identity.dedupe(owners, volume) == ["AAPL", "GOOGL", "NEW"]
