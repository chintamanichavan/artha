"""Coverage: the share of S&P members the price store can see on a day."""

import pandas as pd
import pytest

import coverage
import pit
import scorecard


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """Prices for AAA (live) and BRK-B; DEAD stopped trading in 2010."""
    monkeypatch.setattr(pit, "PIT_ROOT", tmp_path / "pit")

    def row(sym, date):
        return {"symbol": sym, "date": date, "open": 10.0, "high": 10.0, "low": 10.0,
                "close": 10.0, "volume": 100, "source": "test"}

    pit.write_snapshot("prices_eod", pd.DataFrame([
        row("AAA", "2010-06-29"), row("AAA", "2020-06-30"),
        row("BRK-B", "2020-06-26"),
        row("DEAD", "2010-06-30"),
        row("OLD", "2020-06-20"),  # ten days early: outside the window
    ]), snapshot_id="20260101T000000Z")
    lists = {"2010-06-30": ["AAA", "DEAD"], "2020-06-30": ["AAA", "BRK.B", "DEAD", "OLD"]}
    monkeypatch.setattr(scorecard, "members", lambda day: lists[day])
    return pit.connect()


def test_coverage_counts_members_priced_in_the_week_before(store):
    rows = coverage.coverage(store, ["2010-06-30", "2020-06-30"])
    assert rows == [
        {"date": "2010-06-30", "members": 2, "priced": 2, "other_company": 0, "share": 1.0},
        {"date": "2020-06-30", "members": 4, "priced": 2, "other_company": 0, "share": 0.5},
    ]


def test_prices_of_another_company_are_not_counted(store):
    class Names:
        def prices_belong(self, ticker, day):
            return ticker != "DEAD"

    rows = coverage.coverage(store, ["2010-06-30"], Names())
    assert rows[0]["priced"] == 1 and rows[0]["other_company"] == 1


def test_table_prints_one_line_per_day(store):
    text = coverage.table(coverage.coverage(store, ["2020-06-30"]))
    assert text.splitlines()[1] == "2020-06-30        4       2          0    50%"
