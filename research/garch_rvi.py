"""GARCH(1,1)-t, GJR-GARCH-t and RVI in the same walk-forward test as HAR.

    python -m research.garch_rvi IMOEX

Needs data/IMOEX_daily.csv and the RVI candle archive (python -m volatility.moex RVI 2013-12-01 2026-12-30).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from arch import arch_model

from volatility import moex
from volatility.models import TEST_START, dm, ewma, har, qlike

REFIT, MIN_TRAIN = 21, 500  # GARCH parameters are refitted monthly, the variance is updated daily


def garch(ret, gjr):
    """Variance forecast for t+1 from main-session returns up to and including t."""
    x = ret * 100
    out = np.full(len(x), np.nan)
    for i in range(MIN_TRAIN - 1, len(x), REFIT):
        kw = dict(mean="Constant", vol="GARCH", p=1, o=int(gjr), q=1, dist="t")
        fit = arch_model(x[: i + 1], **kw).fit(disp="off", show_warning=False)
        if fit.convergence_flag:
            print("GARCH did not converge, day", i, file=sys.stderr)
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
    """RVI at 18:40: last 10-minute candle of the main session. Daily variance = (RVI/100)^2/252."""
    c = moex.load("RVI")
    m = c.begin.dt.hour * 60 + c.begin.dt.minute
    c = c[(m >= 600) & (m <= 1110)]
    v = c.groupby(c.begin.dt.normalize()).close.last().reindex(days)
    print("days without RVI (previous value used):", int(v.loc["2014":].isna().sum()))
    return ((v.ffill(limit=5) / 100) ** 2 / 252).values


def ols_log(rv, cols, min_train=MIN_TRAIN):
    """log RV_{t+1} on a constant and log(cols): expanding window, re-estimated daily."""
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
    """iv: daily variance implied by RVI, known on the evening of each day in d."""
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
                             "actual/forecast": p.rv.mean() / p[m].mean(),
                             "DM vs HAR": np.nan if m == "har" else dm(q[m], q["har"])} for m in ms}).T.round(3)


if __name__ == "__main__":
    t = sys.argv[1]
    d = pd.read_csv(moex.ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)
    d = d[d.ok]
    res, nxt, b = run(d, rvi_at_close(d.index))
    res.to_csv(moex.ROOT / "data" / f"{t}_garch_forecasts.csv")
    x = res.loc[TEST_START:].dropna()
    shock = x.index.year.isin([2020, 2022])
    for name, p in {"full test": x, "excl. 2020 and 2022": x[~shock], "2020 and 2022": x[shock], "since 2025": x.loc["2025":]}.items():
        print(f"\n{name}: {len(p)} days  (DM > 0: HAR is better)\n{table(p).to_string()}")
    print("\nhar_rvi beta (const, d, w, m, rvi):", b.round(3))
    print("next-session σ forecast, %:", (100 * nxt ** 0.5).round(3).to_dict())
