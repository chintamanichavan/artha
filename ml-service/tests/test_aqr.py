"""The AQR loader: parsing, dated copies, and the published VME numbers."""

import datetime as dt

import numpy as np
import openpyxl
import pytest

import aqr


def test_month_reads_text_and_datetime_dates():
    assert aqr.month("12/31/1930") == "193012"
    assert aqr.month("1/31/2010") == "201001"
    assert aqr.month(dt.datetime(1972, 1, 31)) == "197201"
    assert aqr.month("Notes:") is None
    assert aqr.month(None) is None


def _book(path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Factors"
    for row in rows:
        ws.append(row)
    wb.save(path)


def test_parse_sheet_starts_at_date_row_and_skips_empty_cells(tmp_path):
    path = tmp_path / "f.xlsx"
    _book(path, [
        ["AQR Capital Management — some factors"],
        [],
        ["DATE", "USA", "JPN"],
        ["12/31/1930", 0.01, None],
        [dt.datetime(1931, 1, 31), -0.02, 0.005],
        [],
        ["Source: AQR"],
    ])
    assert aqr.parse_sheet(path, "Factors") == {
        "193012": {"USA": 0.01},
        "193101": {"USA": -0.02, "JPN": 0.005},
    }


def test_parse_sheet_reads_a_header_with_an_empty_first_cell(tmp_path):
    """The TSMOM file names its columns on a row that starts empty."""
    path = tmp_path / "f.xlsx"
    _book(path, [
        ["Time Series Momentum: Factors, Monthly"],
        [None, "TSMOM", "TSMOM^EQ"],
        [dt.datetime(1985, 1, 31), 0.043, 0.153],
    ])
    assert aqr.parse_sheet(path, "Factors") == {"198501": {"TSMOM": 0.043, "TSMOM^EQ": 0.153}}


def test_parse_sheet_without_dated_rows_fails_loudly(tmp_path):
    path = tmp_path / "f.xlsx"
    _book(path, [["no table here"]])
    with pytest.raises(ValueError):
        aqr.parse_sheet(path, "Factors")


class _Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


@pytest.fixture()
def fake_aqr(tmp_path, monkeypatch):
    """ROOT in a temp folder; each fetch returns a numbered body."""
    calls = []

    def get(url, **_):
        calls.append(url)
        return _Response(f"body {len(calls)}".encode())

    monkeypatch.setattr(aqr, "ROOT", tmp_path)
    monkeypatch.setattr(aqr.httpx, "get", get)
    return calls


def test_download_keeps_one_copy_per_day_and_never_overwrites(fake_aqr):
    first = aqr.download("bab", dt.date(2026, 11, 1))
    again = aqr.download("bab", dt.date(2026, 11, 1))
    later = aqr.download("bab", dt.date(2026, 11, 20))
    assert first == again and len(fake_aqr) == 2
    assert first.read_bytes() == b"body 1"
    assert later.read_bytes() == b"body 2"
    assert [p.stem for p in aqr.copies("bab")] == ["2026-11-01", "2026-11-20"]


def test_replay_reads_the_copy_saved_by_that_day(fake_aqr):
    aqr.download("bab", dt.date(2026, 11, 1))
    aqr.download("bab", dt.date(2026, 11, 20))
    assert aqr.workbook("bab", dt.date(2026, 11, 19)).stem == "2026-11-01"
    assert aqr.workbook("bab", dt.date(2026, 11, 20)).stem == "2026-11-20"
    with pytest.raises(FileNotFoundError):
        aqr.workbook("bab", dt.date(2026, 10, 31))
    assert len(fake_aqr) == 2  # a replay never downloads


def test_a_stale_copy_is_refreshed_and_a_fresh_one_is_not(fake_aqr):
    today = dt.date.today()
    aqr.download("bab", today - dt.timedelta(days=aqr.REFRESH_DAYS))
    assert aqr.workbook("bab").stem == today.isoformat()
    assert aqr.workbook("bab").stem == today.isoformat()
    assert len(fake_aqr) == 2


def _sharpe(r):
    return r.mean() / r.std(ddof=1) * np.sqrt(12)


@pytest.mark.skipif(not aqr.copies("vme"), reason="no saved copy of AQR's VME file")
def test_vme_file_reproduces_the_papers_us_rows():
    """Table I of Value and Momentum Everywhere (J. Finance 2013), US stocks,
    Jan 1972 - Jul 2011, from AQR's static paper file."""
    path = aqr.copies("vme")[0]
    tert = aqr.parse_sheet(path, "VME Portfolios")
    legs = {"VAL1US", "VAL3US", "MOM1US", "MOM3US"}
    months = [m for m in sorted(tert) if legs <= tert[m].keys()]
    val = np.array([tert[m]["VAL3US"] - tert[m]["VAL1US"] for m in months])
    mom = np.array([tert[m]["MOM3US"] - tert[m]["MOM1US"] for m in months])
    assert (months[0], months[-1], len(months)) == ("197202", "201107", 474)
    assert _sharpe(val) == pytest.approx(0.29, abs=0.01)
    assert _sharpe(mom) == pytest.approx(0.33, abs=0.01)
    assert _sharpe(0.5 * val + 0.5 * mom) == pytest.approx(0.63, abs=0.01)
    assert np.corrcoef(val, mom)[0, 1] == pytest.approx(-0.53, abs=0.01)

    fac = aqr.parse_sheet(path, "VME Factors")
    both = [m for m in sorted(fac) if {"VAL^US", "MOM^US"} <= fac[m].keys()]
    v = np.array([fac[m]["VAL^US"] for m in both])
    m_ = np.array([fac[m]["MOM^US"] for m in both])
    assert _sharpe(v) == pytest.approx(0.26, abs=0.01)
    assert _sharpe(m_) == pytest.approx(0.45, abs=0.01)
    assert _sharpe(0.5 * v + 0.5 * m_) == pytest.approx(0.86, abs=0.01)
    assert np.corrcoef(v, m_)[0, 1] == pytest.approx(-0.65, abs=0.01)
