"""AQR data library: factor returns from the workbooks AQR publishes.

These are the benchmarks the factor book is checked against (BAB, QMJ,
TSMOM, timely-price value, Value and Momentum Everywhere).

AQR rebuilds each file's whole history on every update, so a download is
kept as its own dated copy and never overwritten. A replay of a past month
asks for the copy that existed then, and sees what the book saw.
"""

import datetime as dt
from pathlib import Path

import httpx
import openpyxl

URL = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/{}.xlsx"
FILES = {
    "bab": "Betting-Against-Beta-Equity-Factors-Monthly",
    "qmj": "Quality-Minus-Junk-Factors-Monthly",
    "tsmom": "Time-Series-Momentum-Factors-Monthly",
    "devil": "The-Devil-in-HMLs-Details-Factors-Monthly",
    "vme": "Value-and-Momentum-Everywhere-Original-Paper-Data",
}
ROOT = Path(__file__).parent / "data" / "aqr"
REFRESH_DAYS = 7
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}


def month(cell) -> str | None:
    """YYYYMM from a date cell: a datetime, or text like '12/31/1930'."""
    if isinstance(cell, dt.datetime):
        return f"{cell.year:04d}{cell.month:02d}"
    if isinstance(cell, str) and cell.count("/") == 2:
        m, _, y = cell.split("/")
        if m.isdigit() and y.isdigit():
            return f"{int(y):04d}{int(m):02d}"
    return None


def parse_sheet(path: Path, sheet: str) -> dict[str, dict[str, float]]:
    """{YYYYMM: {column: monthly return as a fraction}} from one sheet.

    The table starts at the first row with a date in its first cell; the
    column names are on the row above it (its first cell may be 'DATE' or
    empty). The table ends at the first row without a date. Empty cells are
    left out. Formula cells are read as the values Excel saved with them."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        header, above = None, None
        out: dict[str, dict[str, float]] = {}
        for row in wb[sheet].iter_rows(values_only=True):
            key = month(row[0]) if row else None
            if key is None:
                if out:
                    break
                above = row
                continue
            if header is None:
                header = above or ()
            out[key] = {str(h): float(v) for h, v in zip(header[1:], row[1:])
                        if h is not None and isinstance(v, (int, float))
                        and not isinstance(v, bool)}
        if not out:
            raise ValueError(f"no dated rows in sheet {sheet!r} of {path.name}")
        return out
    finally:
        wb.close()


def copies(name: str) -> list[Path]:
    """Every saved copy of a file, oldest first. Copies are named by the
    day they were downloaded, YYYY-MM-DD.xlsx."""
    return sorted((ROOT / name).glob("????-??-??.xlsx"))


def download(name: str, today: dt.date | None = None) -> Path:
    """Fetch a file and save it as today's copy. An existing copy for the
    same day is kept, not replaced."""
    today = today or dt.date.today()
    path = ROOT / name / f"{today.isoformat()}.xlsx"
    if path.exists():
        return path
    r = httpx.get(URL.format(FILES[name]), headers=UA, timeout=120,
                  follow_redirects=True)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.rename(path)
    return path


def workbook(name: str, as_of: dt.date | None = None) -> Path:
    """The copy to read. With as_of, the newest copy saved on or before that
    day (a replay never downloads). Without it, the newest copy, fetched
    again when it is older than REFRESH_DAYS."""
    saved = copies(name)
    if as_of is not None:
        before = [p for p in saved if p.stem <= as_of.isoformat()]
        if not before:
            raise FileNotFoundError(f"no copy of {name} saved by {as_of}")
        return before[-1]
    today = dt.date.today()
    if saved and (today - dt.date.fromisoformat(saved[-1].stem)).days < REFRESH_DAYS:
        return saved[-1]
    return download(name, today)


def series(name: str, sheet: str, as_of: dt.date | None = None) -> dict[str, dict[str, float]]:
    """One sheet of one AQR file, e.g. series("bab", "BAB Factors")["201001"]["USA"]."""
    return parse_sheet(workbook(name, as_of), sheet)
