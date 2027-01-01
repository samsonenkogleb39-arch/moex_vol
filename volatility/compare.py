"""HAR and HAR-X against naive and EWMA on any ticker.

    python -m volatility.compare IMOEX SBER GAZP
"""
import sys

import numpy as np
import pandas as pd

from . import moex
from .harx import features, ols, rvi_var
from .models import TEST_START, dm, ewma, har, qlike


def run(t):
    d = pd.read_csv(moex.ROOT / "data" / f"{t}_daily.csv", index_col=0, parse_dates=True)
    d = d[d.ok]
    F, y = features(d, rvi_var(d.index)), np.r_[np.log(d.rv.values)[1:], np.nan]
    rv = d.rv.values
    f = pd.DataFrame({"naive": rv, "ewma_rv": ewma(rv), "har": har(rv)[0], "har_x": ols(F.values, y)}, index=d.index)
    res = f.shift(1)
    res["rv"] = rv
    return res, f.iloc[-1], d, F


def losses(res):
    x = res.loc[TEST_START:].dropna()
    return pd.DataFrame({m: qlike(x.rv, x[m]) for m in x if m != "rv"})


def table(q):
    return pd.DataFrame({"QLIKE": q.mean(), "DM vs HAR": {m: np.nan if m == "har" else dm(q[m], q.har) for m in q}}).round(3)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        res, nxt, d, _ = run(t)
        res.to_csv(moex.ROOT / "data" / f"{t}_forecasts.csv")
        q = losses(res)
        shock = q.index.year.isin([2020, 2022])
        cuts = {"full test": slice(None), "excl. 2020 and 2022": ~shock, "2020 and 2022": shock, "since 2025": q.index.year >= 2025}
        print(f"\n=== {t}: {len(q)} test days (DM < 0: better than HAR)")
        print(pd.concat({f"{n}": table(q[k]) for n, k in cuts.items()}, axis=1).to_string())
        print("next-session σ forecast, %:", (100 * nxt ** 0.5).round(3).to_dict())
