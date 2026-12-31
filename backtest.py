"""Размер позиции по прогнозу волатильности: .venv/bin/python backtest.py

Утром дня t (10:05) по прогнозу, записанному вечером t-1, ставим долю w = цель / прогноз σ, не больше 1.
Держим до 10:05 следующей сессии, остаток капитала лежит под ключевую ставку.
Прогноз покрывает только основную сессию, поэтому каждую модель переводим в σ за полные сутки
своим коэффициентом по прошлым данным: модели различаются динамикой, а не средним уровнем.
"""
import numpy as np
import pandas as pd

import moex
from baseline import TEST_START
from compare import run

TARGET, CAP, COST = 0.10, 1.0, 0.0005  # годовая σ, максимум доли, комиссия с оборота
MODELS = ["naive", "ewma_rv", "har", "har_x"]
# дни дивидендных отсечек: добавляем обратно разрыв открытия сверх индекса (приближение дивиденда)
EX_DIV = {"SBER": ["2018-06-25", "2019-06-11", "2020-10-02", "2021-05-11", "2023-05-10", "2024-07-11", "2025-07-18", "2026-07-20"],
          "GAZP": ["2018-07-18", "2019-07-17", "2020-07-15", "2021-07-14", "2022-10-10"]}


def daily_table(t):
    return pd.read_csv(moex.ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)


def index_dividends():
    """Дневная дивидендная доходность индекса: MCFTR (полная доходность) минус IMOEX."""
    f = moex.ROOT / "data" / "mcftr.csv"
    if not f.exists():
        s, out = moex.session(), {}
        for name in ("MCFTR", "IMOEX"):
            rows = []  # официальные цены закрытия: у дневных свечей двух индексов разное время конца дня
            while True:
                r = s.get(moex.BASE.replace("iss/engines", "iss/history/engines") + f"stock/markets/index/securities/{name}.json",
                          params={"iss.meta": "off", "from": "2016-01-01", "till": "2026-12-30", "start": len(rows),
                                  "history.columns": "TRADEDATE,CLOSE"}, timeout=40)
                r.raise_for_status()
                page = r.json()["history"]["data"]
                if not page:
                    break
                rows += page
            out[name] = pd.Series({pd.Timestamp(k): v for k, v in rows})
        pd.DataFrame(out).rename_axis("day").to_csv(f)
    p = np.log(pd.read_csv(f, index_col=0, parse_dates=True).dropna())
    level = p.MCFTR - p.IMOEX
    # с 28.09.2026 закрытия двух индексов в ISS расходятся по времени: накопленное за хвост делим поровну
    tail = level.index > "2026-09-25"
    x = level.diff()
    x[tail] = (level.iloc[-7:].median() - level[~tail].iloc[-1]) / tail.sum()
    return x


def prepare(t):
    """forecast: σ² на сессию t, известная утром t; ret: доходность 10:05 t -> 10:05 следующей сессии."""
    d = daily_table(t)  # все дни, включая неполные: из позиции в них не выйти задним числом
    res = run(t)[0]
    f = res[MODELS].reindex(d.index).ffill()
    lr = np.log(d.p_start.shift(-1) / d.p_start)
    if t == "IMOEX":
        div = index_dividends().reindex(d.index).fillna(0)
        lr += div.shift(-1)
    else:
        ex = d.gap - daily_table("IMOEX").gap.reindex(d.index)
        for day in EX_DIV[t]:
            lr[d.index[d.index.get_loc(day) - 1]] -= ex[day]
    days = -d.index.to_series().diff(-1).dt.days
    rate = pd.read_csv(moex.ROOT / "data" / "key_rate.csv", index_col=0, parse_dates=True).rate
    rf = rate.reindex(d.index, method="ffill") / 100 * days / 365
    ok = lr.notna() & f.notna().all(axis=1)
    return f[ok], np.expm1(lr[ok]), rf[ok]


def weights(f, ret, target=TARGET, cap=CAP):
    s = np.sqrt(f)
    # E|r| = σ·sqrt(2/π); модуль устойчивее квадрата к 24.02.2022. shift(2): только завершённые сделки
    a = ret.abs().expanding(250).mean().shift(2) * np.sqrt(np.pi / 2)
    k = s.expanding(250).mean().shift(2).rdiv(a, axis=0)
    return (target / np.sqrt(252) / (s * k)).clip(upper=cap)


def pnl(w, ret, rf, cost=COST):
    """Избыточная над ставкой доходность за день после комиссии."""
    turn = w.diff().abs().fillna(w.iloc[0])
    return w * (ret - rf) - cost * turn, turn


def stats(e, rf, w, turn):
    eq = (1 + e + rf).cumprod()
    roll = e.rolling(22).std().dropna() * 252 ** 0.5
    return {"Sharpe": e.mean() / e.std() * 252 ** 0.5, "σ год %": 100 * e.std() * 252 ** 0.5,
            "просадка %": 100 * (eq / np.maximum(eq.cummax(), 1) - 1).min(), "доход год %": 100 * (eq.iloc[-1] ** (252 / len(e)) - 1),
            "разброс σ": roll.std() / roll.mean(), "худший день %": 100 * (e + rf).min(),
            "доля": w.mean(), "оборот/год": turn.mean() * 252}


def book(t, target=TARGET, cap=CAP, cost=COST, start=TEST_START, end=None):
    """Дневные результаты всех стратегий с start. 'пост. доля' - та же средняя доля, что у HAR (знаем её задним числом)."""
    f, ret, rf = prepare(t)
    w = weights(f, ret, target, cap).loc[start:end]
    ret, rf = ret.loc[start:end], rf.loc[start:end]
    w.insert(0, "купил и держу", 1.0)
    w.insert(1, "пост. доля", w.har.mean())
    e, turn = {}, {}
    for m in w:
        e[m], turn[m] = pnl(w[m], ret, rf, cost)
    return pd.DataFrame(e), w, pd.DataFrame(turn), rf


if __name__ == "__main__":
    for t in ["IMOEX", "SBER", "GAZP"]:
        e, w, turn, rf = book(t)
        (1 + e.add(rf, axis=0)).cumprod().to_csv(moex.ROOT / "data" / f"{t}_backtest.csv")
        print(f"\n=== {t}: {len(e)} дней, {e.index[0].date()} - {e.index[-1].date()}, цель σ {TARGET:.0%}")
        print(pd.DataFrame({m: stats(e[m], rf, w[m], turn[m]) for m in e}).T.round(2).to_string())
