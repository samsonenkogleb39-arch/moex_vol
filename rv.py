"""Дневная реализованная дисперсия из минутных свечей -> data/<тикер>_daily.csv

RV_t: сумма квадратов 5-минутных лог-доходностей, 10:05-18:40 МСК.
Первые 5 минут исключены: акции открываются не одновременно, и ночной гэп
попадает в первые минутные свечи индекса. Он сохранён в столбце gap.
"""
import sys

import numpy as np
import pandas as pd

import moex

OPEN, START, CLOSE = 600, 605, 1120  # минуты от полуночи: 10:00, 10:05, 18:40
WEEKEND_SESSIONS = pd.Timestamp("2025-03-01")  # с этой даты сб/вс - отдельные тонкие сессии
MIN_COVERAGE = 0.75


def daily(c):
    c = c.assign(day=c.begin.dt.normalize(), m=c.begin.dt.hour * 60 + c.begin.dt.minute)
    c = c[(c.m >= OPEN) & (c.m < CLOSE)]
    c = c[~((c.day >= WEEKEND_SESSIONS) & (c.day.dt.dayofweek > 4))]
    rows = []
    for day, g in c.groupby("day"):
        # цена на конец каждой минуты; пропуски тянем вперёд внутри дня
        p = pd.Series(g.close.values, g.m.values + 1).reindex(range(OPEN + 1, CLOSE + 1)).ffill()
        grid = p.loc[START:CLOSE:5]
        r = np.log(grid).diff().dropna()
        rows.append((day, (r ** 2).sum(), r.sum(), grid.bfill().iloc[0], grid.iloc[-1],
                     len(g) / (CLOSE - OPEN), (r != 0).mean()))
    d = pd.DataFrame(rows, columns=["day", "rv", "ret", "p_start", "p_close", "coverage", "moving"]).set_index("day")
    d["gap"] = np.log(d.p_start / d.p_close.shift())
    d["days_since_prev"] = d.index.to_series().diff().dt.days
    # moving: доля 5-минуток, где цена менялась; в праздники индекс бывает "заморожен"
    d["ok"] = (d.coverage >= MIN_COVERAGE) & (d.moving >= MIN_COVERAGE)
    return d


def index_days_only(d, days):
    """В праздники акции иногда торгуются тонкой сессией, а индекс нет: такие дни убираем, гэп считаем через них."""
    d = d[d.index.isin(days)].copy()
    d["gap"] = np.log(d.p_start / d.p_close.shift())
    d["days_since_prev"] = d.index.to_series().diff().dt.days
    return d


if __name__ == "__main__":
    t = sys.argv[1]
    d = daily(moex.load(t))
    if t != "IMOEX":
        days = pd.read_csv(moex.ROOT / "data" / "IMOEX_daily.csv", index_col=0, parse_dates=True).index
        print("праздничные сессии убраны:", [str(x.date()) for x in d.index.difference(days)])
        d = index_days_only(d, days)
    d.to_csv(moex.ROOT / "data" / f"{t}_daily.csv")
    print(len(d), "дней; отброшено неполных:", (~d.ok).sum())
