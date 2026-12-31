"""LightGBM и SHAP против HAR в том же walk-forward.

.venv-ml/bin/python ml.py IMOEX   (сначала classic.py: берём его RVI и таблицу)

har_x - линейная модель на тех же признаках: отделяет пользу новых данных от пользы нелинейности.
Гиперпараметры выбраны на 2016-2017, тест с 2018 в подборе не участвует.
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

import moex
from baseline import TEST_START, dm, har, qlike
from harx import features, ols, rvi_var

REFIT, MIN_TRAIN, SEEDS = 21, 480, 5
GRID = [dict(num_leaves=l, min_data_in_leaf=m, n=n) for l, m, n in itertools.product([4, 8, 16], [20, 50], [100, 200, 400])]
FIXED = dict(objective="l2", learning_rate=0.03, bagging_fraction=0.7, bagging_freq=1, feature_fraction=0.7,
             lambda_l2=1.0, verbose=-1, num_threads=1, deterministic=True, force_row_wise=True)


def walk(X, y, p, start, stop, seeds=SEEDS):
    """Прогноз log RV_{t+1} для t из [start, stop); обучение на парах (X_j, y_j), j < t."""
    out, shap = np.full(len(X), np.nan), np.full((len(X), X.shape[1] + 1), np.nan)
    p = dict(p)
    n = p.pop("n")
    for i in range(start, stop, REFIT):
        tr = np.flatnonzero(np.isfinite(X[:i]).all(1))
        j = np.arange(i, min(i + REFIT, stop))
        ds = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
        acc = sum(lgb.train({**FIXED, **p, "seed": s}, ds, n).predict(X[j], pred_contrib=True) for s in range(seeds)) / seeds
        out[j], shap[j] = acc.sum(1), acc  # вклады SHAP в сумме дают прогноз
    return out, shap


def to_level(logf, y):
    """exp с поправкой Йенсена; дисперсия ошибки - по 250 последним уже известным прогнозам."""
    e = pd.Series(y - logf)  # ошибка прогноза дня j известна только в день j+1
    s2 = e.rolling(250, min_periods=100).var().shift(1).values
    return np.exp(logf + s2 / 2)


def tune(X, y, a, b):
    with ProcessPoolExecutor(6) as ex:
        fs = [ex.submit(walk, X[:b], y[:b], p, a, b, 2) for p in GRID]
        loss = [np.mean((y[a:b] - f.result()[0][a:b]) ** 2) for f in fs]
    k = int(np.argmin(loss))
    print(f"подбор на 2016-2017: лучший {GRID[k]}, MSE log {loss[k]:.4f}; худший {max(loss):.4f}")
    return GRID[k]


def run(d, iv, p=None):
    F = features(d, iv)
    X, y = F.values, np.r_[np.log(d.rv.values)[1:], np.nan]
    a = d.index.searchsorted(pd.Timestamp("2016-01-01"))
    # цель дня t - это t+1, поэтому последний день подбора отстоит от теста на сутки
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
    for name, k in {"весь тест": slice(None), "без 2020 и 2022": ~shock, "2020 и 2022": shock, "с 2025": x.index.year >= 2025}.items():
        print(f"\n{name}: {len(q[k])} дней (DM < 0: лучше HAR)\n{table(q[k]).to_string()}")
    print("\nпо годам\n", q.groupby(q.index.year).mean().round(3).to_string())
    s = shap.loc[TEST_START:]
    print("\nSHAP, средний |вклад| в log RV:\n", s.abs().mean().sort_values(ascending=False).round(3).to_string())
    print("\nпрогноз σ на след. сессию, %:", (100 * nxt ** 0.5).round(3).to_dict())
