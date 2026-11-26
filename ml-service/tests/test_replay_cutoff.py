"""A known_by cutoff rebuilds a past decision from what was stored then,
even after later downloads correct the history."""

import duckdb
import pandas as pd
import pytest

import pit
import pricer
import proof
import scorecard


def _price(sym, date, close):
    return {"symbol": sym, "date": date, "open": close, "high": close, "low": close,
            "close": close, "volume": 1000, "source": "test"}


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """Prices and a share count stored on 1 March, then a download on 1 April
    that changes every close and restates the share count. Returns an
    instant between the two."""
    monkeypatch.setattr(pit, "PIT_ROOT", tmp_path / "pit")
    pit.write_snapshot("prices_eod", pd.DataFrame([
        _price("AAA", "2026-01-30", 10.0), _price("AAA", "2026-02-27", 11.0),
    ]), snapshot_id="20260301T000000Z")
    pit.write_snapshot("fundamentals", pd.DataFrame([{
        "symbol": "AAA", "cik": "0000000001", "tag": "WeightedAverageNumberOfDilutedSharesOutstanding",
        "period_start": "2025-01-01", "period_end": "2025-12-31", "value": 100.0,
        "unit": "shares", "form": "10-K", "filed_at": "2026-02-01", "vintage": "2026-02-01",
        "source": "test"}]), snapshot_id="20260301T000001Z")
    pit.write_snapshot("corporate_actions", pd.DataFrame([{
        "symbol": "AAA", "date": "2020-06-01", "kind": "split", "value": 1.0,
        "source": "test"}]), snapshot_id="20260301T000002Z")
    between = "2026-03-15T00:00:00+00:00"  # snapshot ids stamp ingested_at
    pit.write_snapshot("prices_eod", pd.DataFrame([
        _price("AAA", "2026-01-30", 20.0), _price("AAA", "2026-02-27", 33.0),
    ]), snapshot_id="20260401T000000Z")
    pit.write_snapshot("fundamentals", pd.DataFrame([{
        "symbol": "AAA", "cik": "0000000001", "tag": "WeightedAverageNumberOfDilutedSharesOutstanding",
        "period_start": "2025-01-01", "period_end": "2025-12-31", "value": 50.0,
        "unit": "shares", "form": "10-K", "filed_at": "2026-01-15", "vintage": "2026-03-15",
        "source": "test"}]), snapshot_id="20260401T000001Z")
    return between


def test_monthly_returns_with_a_cutoff_ignore_later_downloads(store):
    then = proof.monthly_returns(["AAA"], known_by=store)["AAA"].dropna()
    now = proof.monthly_returns(["AAA"])["AAA"].dropna()
    assert then.iloc[0] == pytest.approx(0.10)   # 10 -> 11
    assert now.iloc[0] == pytest.approx(0.65)    # 20 -> 33, the later download


def test_market_values_with_a_cutoff_ignore_later_downloads(store):
    then = pricer.market_values("2026-02-27", ["AAA"], known_by=store)["AAA"]
    now = pricer.market_values("2026-02-27", ["AAA"])["AAA"]
    assert (then["price"], then["shares"]) == (11.0, 100.0)
    assert (now["price"], now["shares"]) == (33.0, 50.0)


def test_scorecard_annual_with_a_cutoff_ignores_later_downloads(store):
    """The April download carries an earlier-filed figure (50), which the
    scorecard prefers once it is stored; on 15 March it was not yet known."""
    conn = duckdb.connect()
    pricer._store(conn, "fundamentals")
    then = scorecard.annual(conn, "2026-02-27", ["AAA"], known_by=store)
    now = scorecard.annual(conn, "2026-02-27", ["AAA"])
    assert then["shares"].tolist() == [100.0]
    assert now["shares"].tolist() == [50.0]
