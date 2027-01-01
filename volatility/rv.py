"""Daily realized variance from minute candles -> data/<ticker>_daily.csv

    python -m volatility.rv IMOEX

RV_t is the sum of squared 5-minute log returns, 10:05-18:40 Moscow time.
The first 5 minutes are excluded: stocks do not open simultaneously, so the overnight gap
leaks into the first minute candles of the index. It is kept separately in the gap column.
"""
import sys

import numpy as np
import pandas as pd

from . import moex

OPEN, START, CLOSE = 600, 605, 1120  # minutes since midnight: 10:00, 10:05, 18:40
WEEKEND_SESSIONS = pd.Timestamp("2025-03-01")  # from this date Sat/Sun are separate, thinly traded sessions
MIN_COVERAGE = 0.75


def daily(c):
    c = c.assign(day=c.begin.dt.normalize(), m=c.begin.dt.hour * 60 + c.begin.dt.minute)
    c = c[(c.m >= OPEN) & (c.m < CLOSE)]
    c = c[~((c.day >= WEEKEND_SESSIONS) & (c.day.dt.dayofweek > 4))]
    rows = []
    for day, g in c.groupby("day"):
        # price at the end of each minute; gaps are forward-filled within the day
        p = pd.Series(g.close.values, g.m.values + 1).reindex(range(OPEN + 1, CLOSE + 1)).ffill()
        grid = p.loc[START:CLOSE:5]
        r = np.log(grid).diff().dropna()
        rows.append((day, (r ** 2).sum(), r.sum(), grid.bfill().iloc[0], grid.iloc[-1],
                     len(g) / (CLOSE - OPEN), (r != 0).mean()))
    d = pd.DataFrame(rows, columns=["day", "rv", "ret", "p_start", "p_close", "coverage", "moving"]).set_index("day")
    d["gap"] = np.log(d.p_start / d.p_close.shift())
    d["days_since_prev"] = d.index.to_series().diff().dt.days
    # moving: share of 5-minute bars in which the price changed; the index can be frozen on holidays
    d["ok"] = (d.coverage >= MIN_COVERAGE) & (d.moving >= MIN_COVERAGE)
    return d


def index_days_only(d, days):
    """Drop thin holiday sessions, when stocks trade but the index does not; the gap is measured across them."""
    d = d[d.index.isin(days)].copy()
    d["gap"] = np.log(d.p_start / d.p_close.shift())
    d["days_since_prev"] = d.index.to_series().diff().dt.days
    return d


if __name__ == "__main__":
    t = sys.argv[1]
    d = daily(moex.load(t))
    if t != "IMOEX":
        days = pd.read_csv(moex.ROOT / "data" / "IMOEX_daily.csv", index_col=0, parse_dates=True).index
        print("holiday sessions dropped:", [str(x.date()) for x in d.index.difference(days)])
        d = index_days_only(d, days)
    d.to_csv(moex.ROOT / "data" / f"{t}_daily.csv")
    print(len(d), "days; incomplete:", (~d.ok).sum())
