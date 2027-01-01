"""Naive, EWMA and HAR forecasts of daily RV, plus the QLIKE loss and the Diebold-Mariano test.

    python -m volatility.models IMOEX

Every forecast for day t+1 uses data up to and including day t.
"""
import sys

import numpy as np
import pandas as pd

from .moex import ROOT

TEST_START = "2018-01-01"


def ewma(x, lam=0.94, warm=22):
    out = np.full(len(x), np.nan)
    s = x[:warm].mean()
    for i in range(warm, len(x)):
        s = lam * s + (1 - lam) * x[i]
        out[i] = s
    return out


def har(rv, min_train=500):
    """log-HAR: OLS on an expanding window, re-estimated every day."""
    l = np.log(rv)
    # weekly and monthly components: log of the average RV
    s = pd.Series(rv)
    X = np.column_stack([np.ones(len(rv)), l, np.log(s.rolling(5).mean()), np.log(s.rolling(22).mean())])
    y = np.r_[l[1:], np.nan]
    valid = np.isfinite(X).all(1)
    out, betas = np.full(len(rv), np.nan), np.full((len(rv), 4), np.nan)
    for i in range(len(rv)):
        tr = np.flatnonzero(valid[:i])  # pairs (X_j, y_j), j<i: y_j = RV_{j+1} is already known on day i
        if len(tr) < min_train or not valid[i]:
            continue
        b, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        s2 = ((y[tr] - X[tr] @ b) ** 2).sum() / (len(tr) - 4)
        out[i], betas[i] = np.exp(X[i] @ b + s2 / 2), b
    return out, betas


def qlike(rv, f):
    return rv / f - np.log(rv / f) - 1


def dm(l1, l2, lags=10):
    """Diebold-Mariano with Newey-West (HAC) variance. Negative: model 1 is better."""
    d = np.asarray(l1 - l2)
    e, n = d - d.mean(), len(d)
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return d.mean() / np.sqrt(v / n)


def run(d):
    d = d[d.ok]
    rv, day = d.rv.values, d.index
    h, betas = har(rv)
    f = pd.DataFrame({"naive": rv, "ewma_r2": ewma(d.ret.values ** 2), "ewma_rv": ewma(rv), "har": h}, index=day)
    res = f.shift(1)  # the forecast made on the evening of t-1 is aligned with day t
    res["rv"] = rv
    return res, betas[-1], f.iloc[-1]


if __name__ == "__main__":
    t = sys.argv[1]
    d = pd.read_csv(ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)
    res, beta, nxt = run(d)
    res.to_csv(ROOT / "data" / f"{t}_forecasts.csv")
    x = res.loc[TEST_START:].dropna()
    models = [c for c in x if c != "rv"]
    parts = {"full test": x, "excl. 2020 and 2022": x[~x.index.year.isin([2020, 2022])],
             "2020 and 2022": x[x.index.year.isin([2020, 2022])], "since 2025": x.loc["2025":]}
    for name, p in parts.items():
        q = {m: qlike(p.rv, p[m]) for m in models}
        print(f"\n{name}: {len(p)} days")
        print(pd.DataFrame({m: {"QLIKE": q[m].mean(), "MSE*1e8": ((p.rv - p[m]) ** 2).mean() * 1e8,
                                "R2 log": 1 - ((np.log(p.rv) - np.log(p[m])) ** 2).sum() / ((np.log(p.rv) - np.log(p.rv).mean()) ** 2).sum(),
                                "actual/forecast": p.rv.mean() / p[m].mean(),
                                "DM HAR vs": np.nan if m == "har" else dm(q["har"], q[m])} for m in models}).T.round(3).to_string())
    print("\nHAR beta (const, d, w, m):", beta.round(3))
    print("last day:", d.index[-1].date(), "| next-session forecast, daily σ, %:", round(100 * nxt.har ** .5, 3))
