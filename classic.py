"""GARCH(1,1)-t, GJR-GARCH-t и RVI в том же walk-forward, что baseline.py.

.venv/bin/python classic.py IMOEX   (нужны data/IMOEX_daily.csv и data/raw/RVI)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model

import moex
from baseline import TEST_START, dm, ewma, har, qlike

REFIT, MIN_TRAIN = 21, 500  # параметры GARCH переоцениваем раз в месяц, дисперсию обновляем каждый день


def garch(ret, gjr):
    """Прогноз дисперсии на t+1 по доходностям основной сессии до t включительно."""
    x = ret * 100
    out = np.full(len(x), np.nan)
    for i in range(MIN_TRAIN - 1, len(x), REFIT):
        kw = dict(mean="Constant", vol="GARCH", p=1, o=int(gjr), q=1, dist="t")
        fit = arch_model(x[: i + 1], **kw).fit(disp="off", show_warning=False)
        if fit.convergence_flag:
            print("GARCH не сошёлся, день", i, file=sys.stderr)
        mu, om, al, *g, be, _ = fit.params.values
        g = g[0] if g else 0.0
        s2 = fit.conditional_volatility[-1] ** 2
        for j in range(i, min(i + REFIT, len(x))):
            if j > i:
                s2 = nxt
            e = x[j] - mu
            nxt = om + (al + g * (e < 0)) * e * e + be * s2
            out[j] = nxt / 1e4
    return out


def rvi_at_close(days):
    """RVI на 18:40: последняя 10-минутная свеча основной сессии. Дисперсия за день = (RVI/100)^2/252."""
    c = moex.load("RVI")
    m = c.begin.dt.hour * 60 + c.begin.dt.minute
    c = c[(m >= 600) & (m <= 1110)]
    v = c.groupby(c.begin.dt.normalize()).close.last().reindex(days)
    print("дней без RVI (берём прошлое значение):", int(v.loc["2014":].isna().sum()))
    return ((v.ffill(limit=5) / 100) ** 2 / 252).values


def ols_log(rv, cols, min_train=MIN_TRAIN):
    """log RV_{t+1} на константу и log(cols), расширяющееся окно, ежедневная переоценка."""
    X = np.column_stack([np.ones(len(rv))] + [np.log(c) for c in cols])
    y = np.r_[np.log(rv)[1:], np.nan]
    valid = np.isfinite(X).all(1)
    out, k, b = np.full(len(rv), np.nan), X.shape[1], None
    for i in range(len(rv)):
        tr = np.flatnonzero(valid[:i])
        if len(tr) < min_train or not valid[i]:
            continue
        b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        s2 = ((y[tr] - X[tr] @ b) ** 2).sum() / (len(tr) - k)
        out[i] = np.exp(X[i] @ b + s2 / 2)
    return out, b


def run(d, iv):
    """iv: дневная дисперсия из RVI, известная вечером каждого дня из d."""
    rv, ret, s = d.rv.values, d.ret.values, pd.Series(d.rv.values)
    with ProcessPoolExecutor(2) as ex:
        g, j = ex.submit(garch, ret, False), ex.submit(garch, ret, True)
        f = {"naive": rv, "ewma_rv": ewma(rv), "garch": g.result(), "gjr": j.result()}
    f["rvi_raw"] = iv
    f["rvi_cal"], _ = ols_log(rv, [iv])
    f["har"], _ = har(rv)
    f["har_rvi"], b = ols_log(rv, [rv, s.rolling(5).mean().values, s.rolling(22).mean().values, iv])
    f = pd.DataFrame(f, index=d.index)
    res = f.shift(1)
    res["rv"] = rv
    return res, f.iloc[-1], b


def table(p):
    ms = [c for c in p if c != "rv"]
    q = {m: qlike(p.rv, p[m]) for m in ms}
    return pd.DataFrame({m: {"QLIKE": q[m].mean(), "MSE*1e8": ((p.rv - p[m]) ** 2).mean() * 1e8,
                             "факт/прогноз": p.rv.mean() / p[m].mean(),
                             "DM vs HAR": np.nan if m == "har" else dm(q[m], q["har"])} for m in ms}).T.round(3)


if __name__ == "__main__":
    t = sys.argv[1]
    d = pd.read_csv(moex.ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)
    d = d[d.ok]
    res, nxt, b = run(d, rvi_at_close(d.index))
    res.to_csv(moex.ROOT / "data" / f"{t}_forecasts.csv")
    x = res.loc[TEST_START:].dropna()
    shock = x.index.year.isin([2020, 2022])
    for name, p in {"весь тест": x, "без 2020 и 2022": x[~shock], "2020 и 2022": x[shock], "с 2025": x.loc["2025":]}.items():
        print(f"\n{name}: {len(p)} дней  (DM > 0: HAR лучше)\n{table(p).to_string()}")
    print("\nhar_rvi beta (const, d, w, m, rvi):", b.round(3))
    print("прогноз σ на след. сессию, %:", (100 * nxt ** 0.5).round(3).to_dict())
