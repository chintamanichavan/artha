"""The factor book on paper: one decision a month, committed before its outcome.

Each run (a timer, daily) rebuilds the book from the store, then:

- If the latest completed month-end's decision is not on record, it writes
  record/factors/decisions/<day>.json: the netted positions, style weights,
  scale, and the ingest instant it was made from. Only a decision whose month
  has not been earned yet is written, so nothing on record was chosen with
  hindsight.
- For each decision on record whose month has now been earned, it writes
  record/factors/results/<month>.json: the month's return before and after
  costs and financing, and how far today's data would move the positions
  (a check on later revisions of the history).

Files are written once and committed to git, as tracker.py does; a file
that exists is never rewritten. The forward record decides whether the book
goes further: at least 12 monthly results (decided 2026-11-25).

A summary for the Factors page is written to data/factors/summary.json.
"""

import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import combine

DIR = Path(__file__).parent / "record" / "factors"
SUMMARY = Path(__file__).parent / "data" / "factors" / "summary.json"
START = "2026-11-30"        # the first month-end of the forward record
CAPITAL = 100_000           # the paper book's size; costs at this size
NEEDED = 12                 # monthly results before the book is judged


def write_once(path: Path, obj: dict) -> Path:
    """Write a record file; one that exists is never rewritten."""
    if path.exists():
        raise FileExistsError(f"{path} exists: a record is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True))
    return path


def _round(d: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in sorted(d.items()) if abs(v) > 1e-9}


def step(book: pd.DataFrame, known_by: str, start: str = START) -> list[Path]:
    """Write the decisions and results the book now allows. Returns the
    paths written."""
    written = []
    net = f"net_{CAPITAL}"
    for _, row in book.iterrows():
        decided = row["decided"]
        if decided < start:
            continue
        dpath = DIR / "decisions" / f"{decided}.json"
        rpath = DIR / "results" / f"{row['month']}.json"
        earned = not np.isnan(row[net])
        if not dpath.exists():
            if earned:
                continue          # never record a decision after its outcome
            written.append(write_once(dpath, {
                "decided": decided, "month": row["month"], "known_by": known_by,
                "styles": row["styles"], "weights": _round(row["weights"]),
                "leverage": round(float(row["leverage"]), 6),
                "long": round(float(row["long"]), 6), "short": round(float(row["short"]), 6),
                "positions": _round(row["positions"]), "capital": CAPITAL}))
        elif earned and not rpath.exists():
            recorded = json.loads(dpath.read_text())["positions"]
            now = _round(row["positions"])
            moved = max((abs(recorded.get(s, 0.0) - now.get(s, 0.0)) for s in set(recorded) | set(now)), default=0.0)
            written.append(write_once(rpath, {
                "month": row["month"], "decided": decided, "settled_with": known_by,
                "gross_return": float(row["gross_return"]), "financing": float(row["financing"]),
                "cost": float(row[f"cost_{CAPITAL}"]), "net_return": float(row[net]),
                "net_return_10m": float(row["net_10000000"]) if "net_10000000" in row else None,
                "positions_moved_since": round(moved, 6)}))
    return written


def results() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((DIR / "results").glob("*.json"))]


def decisions() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((DIR / "decisions").glob("*.json"))]


def commit(paths: list[Path]) -> None:
    """Commit these record files, leaving anything else staged as it is."""
    if not paths:
        return
    root = DIR.parent.parent
    rel = [str(p.relative_to(root)) for p in paths]
    subprocess.run(["git", "add", "--", *rel], cwd=root, check=True)
    subprocess.run(["git", "commit", "-m", f"Factor book record: {', '.join(p.stem for p in paths)}", "--", *rel],
                   cwd=root, check=True)


# ── The page's summary ──────────────────────────────────────────────────────

STYLE_COLUMN = {"tsmom": "tsmom", "momentum": "momentum", "value": "value"}
GATE_STYLE = {"tsmom_etf": "Trend", "momentum_sp500": "Momentum", "value_bp_sp500": "Value",
              "bab_sp500": "Low beta", "quality_lite_sp500": "Quality-lite"}


def benchmarks() -> dict[str, pd.Series]:
    """Each passing style's published twin, monthly, from the saved copies."""
    import zipfile

    import aqr
    import odds

    ts = aqr.parse_sheet(aqr.copies("tsmom")[-1], "TSMOM Factors")
    dv = aqr.parse_sheet(aqr.copies("bab")[-1], "HML Devil")
    z = zipfile.ZipFile(odds.CACHE / "6_Portfolios_ME_Prior_12_2.zip")
    f = odds.parse_french(z.read(z.namelist()[0]).decode("latin-1"))
    return {
        "tsmom": pd.Series({m: r["TSMOM"] for m, r in ts.items() if "TSMOM" in r}),
        "momentum": pd.Series({m: r["BIG HiPRIOR"] - r["BIG LoPRIOR"] for m, r in f.items()
                               if {"BIG HiPRIOR", "BIG LoPRIOR"} <= r.keys()}),
        "value": pd.Series({m: r["USA"] for m, r in dv.items() if "USA" in r}),
    }


BENCHMARK_NAME = {"tsmom": "AQR trend (58 futures)", "momentum": "French big-company momentum",
                  "value": "AQR timely-price value (US)"}


def gates(log: list[dict]) -> list[dict]:
    """Each style's gate as fixed beforehand and its latest result."""
    pre = {e["params"]["style"]: e["metrics"]["threshold_corr"] for e in log
           if e["kind"] == "factor_gate_preregistered" and "style" in e["params"]}
    out = {}
    for e in log:                         # newest first: keep the first seen
        style = e["params"].get("style")
        if e["kind"] != "factor_gate_result" or style in out or style not in GATE_STYLE:
            continue
        m = e["metrics"]
        corr = m.get("corr", m.get("corr_big_umd", m.get("corr_devil")))
        out[style] = {"style": GATE_STYLE[style], "threshold": pre.get(style), "corr": corr,
                      "passed": bool(m.get("passed")), "months": m.get("months"),
                      "sharpe": m.get("sharpe")}
    return [out[s] for s in GATE_STYLE if s in out]


def summary(books: dict[str, pd.DataFrame], book: pd.DataFrame, log: list[dict], known_by: str) -> dict:
    """Everything the Factors page shows, as plain JSON."""
    def clean(xs):
        return [None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 6) for x in xs]

    bench = benchmarks()
    styles = {}
    for name, b in books.items():
        ours = b.set_index("month")[STYLE_COLUMN[name]].dropna()
        theirs = bench[name].reindex(ours.index)
        styles[name] = {"benchmark": BENCHMARK_NAME[name], "months": list(ours.index),
                        "ours": clean(ours), "theirs": clean(theirs),
                        "corr": round(float(ours.corr(theirs)), 3)}
    earned = book[book[f"net_{CAPITAL}"].notna()]
    stats = {}
    for label, part in (("all", earned), ("since_2016", earned[earned["month"] >= "201601"])):
        stats[label] = {"gross": combine.stats(part["gross_return"]), "net": combine.stats(part[f"net_{CAPITAL}"])}
    live = book.iloc[-1]
    top = sorted(live["positions"].items(), key=lambda kv: -abs(kv[1]))
    record = results()
    return {
        "known_by": known_by,
        "gates": gates(log),
        "styles": styles,
        "book": {"months": list(earned["month"]), "gross": clean(earned["gross_return"]),
                 "net": clean(earned[f"net_{CAPITAL}"]), "stats": stats,
                 "costs_a_year": {"trading": round(float(earned[f"cost_{CAPITAL}"].mean() * 12), 5),
                                  "trading_10m": round(float(earned["cost_10000000"].mean() * 12), 5),
                                  "financing": round(float(earned["financing"].mean() * 12), 5)},
                 "leverage": round(float(earned["leverage"].mean()), 3)},
        "live": {"decided": live["decided"], "month": live["month"], "earned": not np.isnan(live[f"net_{CAPITAL}"]),
                 "styles": live["styles"].split("+"), "weights": _round(live["weights"]),
                 "leverage": round(float(live["leverage"]), 4), "long": round(float(live["long"]), 4),
                 "short": round(float(live["short"]), 4), "count": len(top),
                 "top": [{"symbol": s, "position": round(float(x), 5)} for s, x in top[:20]]},
        "record": {"start": START, "needed": NEEDED, "decisions": len(decisions()), "results": record,
                   "growth": round(float(np.prod([1 + r["net_return"] for r in record])), 6) if record else None},
    }


def main() -> None:
    """Refresh prices, rebuild the book, record what is due, write the summary."""
    import monitor
    import pit_ingest
    import scorecard
    import tracker

    today = dt.date.today().isoformat()
    members = [scorecard.sec_ticker(t) for t in scorecard.members(today)]
    symbols = sorted(set(members) | set(pit_ingest.TREND_ETFS) | {"SPY"})
    print(f"[paperbook] refreshing {len(symbols)} price histories", flush=True)
    tracker.refresh_prices(symbols)
    known_by = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    books = combine.styles(known_by)
    book = combine.run(known_by, books)
    paths = step(book, known_by)
    commit(paths)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary(books, book, monitor.experiments(500), known_by)))
    print(f"[paperbook] wrote {[p.name for p in paths]}; summary {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
