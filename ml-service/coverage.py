"""How much of the S&P 500 the price store can see on a given day.

Companies that left the index and stopped trading are mostly missing from
the store, so backtests over early years lean on the survivors. This
measures how much, so every factor result can be read beside it.
"""

import datetime as dt

import scorecard

WINDOW_DAYS = 7  # a close within the week before the day counts as priced


def priced(conn, day: str, symbols: list[str]) -> set[str]:
    """The symbols with a close in the WINDOW_DAYS up to and including day."""
    start = (dt.date.fromisoformat(day) - dt.timedelta(days=WINDOW_DAYS)).isoformat()
    rows = conn.execute(
        f"""SELECT DISTINCT symbol FROM prices_eod
            WHERE date > CAST(? AS DATE) AND date <= CAST(? AS DATE)
              AND close IS NOT NULL
              AND symbol IN ({','.join('?' * len(symbols))})""",
        [start, day, *symbols]).fetchall()
    return {r[0] for r in rows}


def coverage(conn, days: list[str]) -> list[dict]:
    """For each day: S&P members, how many have a price, and the share."""
    out = []
    for day in days:
        members = [scorecard.sec_ticker(t) for t in scorecard.members(day)]
        seen = priced(conn, day, members)
        out.append({"date": day, "members": len(members), "priced": len(seen),
                    "share": len(seen) / len(members)})
    return out


def table(rows: list[dict]) -> str:
    """The coverage rows as a small text table."""
    lines = ["date        members  priced  share"]
    lines += [f"{r['date']}  {r['members']:7d}  {r['priced']:6d}  {r['share']:5.0%}" for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    import pit

    days = [f"{y}-06-30" for y in range(2005, dt.date.today().year + 1)]
    print(table(coverage(pit.connect(), days)))
