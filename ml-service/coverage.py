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


def coverage(conn, days: list[str], names=None) -> list[dict]:
    """For each day: S&P members, how many have a price, and the share.
    With names (an identity.Map), prices that belong to another company
    are not counted; how many is in 'other_company'."""
    out = []
    for day in days:
        members = [scorecard.sec_ticker(t) for t in scorecard.members(day)]
        seen = priced(conn, day, members)
        wrong = set()
        if names is not None:
            wrong = {t for t in seen if not names.prices_belong(t, dt.date.fromisoformat(day))}
        good = len(seen) - len(wrong)
        out.append({"date": day, "members": len(members), "priced": good,
                    "other_company": len(wrong), "share": good / len(members)})
    return out


def table(rows: list[dict]) -> str:
    """The coverage rows as a small text table."""
    lines = ["date        members  priced  other co.  share"]
    lines += [f"{r['date']}  {r['members']:7d}  {r['priced']:6d}  {r['other_company']:9d}  {r['share']:5.0%}"
              for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    import identity
    import pit

    days = [f"{y}-06-30" for y in range(2005, dt.date.today().year + 1)]
    print(table(coverage(pit.connect(), days, identity.Map(identity.history()))))
