"""LightGBM with SHAP against HAR in the same walk-forward test.

    python -m research.lightgbm_shap IMOEX

har_x is a linear model on the same features: it separates the value of new data from the value of nonlinearity.
Hyperparameters are chosen on 2016-2017; the test period (from 2018) is not used for tuning.
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from volatility import moex
from volatility.harx import features, ols, rvi_var
from volatility.models import TEST_START, dm, har, qlike

REFIT, MIN_TRAIN, SEEDS = 21, 480, 5
GRID = [dict(num_leaves=l, min_data_in_leaf=m, n=n) for l, m, n in itertools.product([4, 8, 16], [20, 50], [100, 200, 400])]
FIXED = dict(objective="l2", learning_rate=0.03, bagging_fraction=0.7, bagging_freq=1, feature_fraction=0.7,
             lambda_l2=1.0, verbose=-1, num_threads=1, deterministic=True, force_row_wise=True)


def walk(X, y, p, start, stop, seeds=SEEDS):
    """Forecast of log RV_{t+1} for t in [start, stop); trained on pairs (X_j, y_j), j < t."""
    out, shap = np.full(len(X), np.nan), np.full((len(X), X.shape[1] + 1), np.nan)
    p = dict(p)
    n = p.pop("n")
    for i in range(start, stop, REFIT):
        tr = np.flatnonzero(np.isfinite(X[:i]).all(1))
        j = np.arange(i, min(i + REFIT, stop))
        ds = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
        acc = sum(lgb.train({**FIXED, **p, "seed": s}, ds, n).predict(X[j], pred_contrib=True) for s in range(seeds)) / seeds
        out[j], shap[j] = acc.sum(1), acc  # SHAP contributions sum to the forecast
    return out, shap


def to_level(logf, y):
    """exp with Jensen correction; error variance comes from the last 250 forecasts with known outcomes."""
    e = pd.Series(y - logf)  # the error of the day-j forecast is known only on day j+1
    s2 = e.rolling(250, min_periods=100).var().shift(1).values
    return np.exp(logf + s2 / 2)


def tune(X, y, a, b):
    with ProcessPoolExecutor(6) as ex:
        fs = [ex.submit(walk, X[:b], y[:b], p, a, b, 2) for p in GRID]
        loss = [np.mean((y[a:b] - f.result()[0][a:b]) ** 2) for f in fs]
    k = int(np.argmin(loss))
    print(f"tuning on 2016-2017: best {GRID[k]}, MSE log {loss[k]:.4f}; worst {max(loss):.4f}")
    return GRID[k]


def run(d, iv, p=None):
    F = features(d, iv)
    X, y = F.values, np.r_[np.log(d.rv.values)[1:], np.nan]
    a = d.index.searchsorted(pd.Timestamp("2016-01-01"))
    # the target of day t is t+1, so tuning ends one day before the test
    b = d.index.searchsorted(pd.Timestamp(TEST_START)) - 1
    p = p or tune(X, y, a, b)
    logf, shap = walk(X, y, p, a, len(X))
    f = pd.DataFrame({"har": har(d.rv.values)[0], "har_x": ols(X, y), "lgbm": to_level(logf, y)}, index=d.index)
    f["har+lgbm"] = (f.har + f.lgbm) / 2
    res = f.shift(1)
    res["rv"] = d.rv
    return res, f.iloc[-1], pd.DataFrame(shap[:, :-1], d.index, F.columns), F, p


def table(q):
    return pd.DataFrame({"QLIKE": q.mean(), "DM vs HAR": {m: np.nan if m == "har" else dm(q[m], q.har) for m in q}}).round(3)


if __name__ == "__main__":
    t = sys.argv[1]
    d = pd.read_csv(moex.ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)
    d = d[d.ok]
    res, nxt, shap, F, p = run(d, rvi_var(d.index))
    res.to_csv(moex.ROOT / "data" / f"{t}_ml_forecasts.csv")
    shap.dropna().to_csv(moex.ROOT / "data" / f"{t}_shap.csv")
    x = res.loc[TEST_START:].dropna()
    q = pd.DataFrame({m: qlike(x.rv, x[m]) for m in x if m != "rv"})
    shock = x.index.year.isin([2020, 2022])
    for name, k in {"full test": slice(None), "excl. 2020 and 2022": ~shock, "2020 and 2022": shock, "since 2025": x.index.year >= 2025}.items():
        print(f"\n{name}: {len(q[k])} days (DM < 0: better than HAR)\n{table(q[k]).to_string()}")
    print("\nby year\n", q.groupby(q.index.year).mean().round(3).to_string())
    s = shap.loc[TEST_START:]
    print("\nSHAP, mean |contribution| to log RV:\n", s.abs().mean().sort_values(ascending=False).round(3).to_string())
    print("\nnext-session σ forecast, %:", (100 * nxt ** 0.5).round(3).to_dict())
