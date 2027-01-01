"""Build the site: forecast, accuracy and calculator -> site/index.html, site/data.json

    python -m volatility.page

Reads history/ and data/ and fills site/template.html. data.json holds the same numbers
plus the "market weather" for other websites. The evening run (daily.py) calls it too.
"""
import json

import numpy as np
import pandas as pd

from . import backtest, moex
from .compare import losses, run
from .daily import MODELS as LIVE_MODELS
from .daily import read_history
from .models import TEST_START

NAMES = {"IMOEX": "MOEX Russia Index", "SBER": "Sberbank", "GAZP": "Gazprom"}
MODELS = {"har_x": "HAR-X", "har": "HAR", "naive": "Naive", "ewma_rv": "EWMA"}
# market weather: a day is ranked among the actual volatilities of the previous 250 sessions
WEATHER = ["sunny", "partly_cloudy", "cloudy", "rain", "storm"]
CUTS = [0.20, 0.50, 0.80, 0.95]


def r(x, n=3):
    return None if pd.isna(x) else round(float(x), n)


def weather(res, nxt):
    """Forecast and actual weather by day on one scale; every scale uses earlier sessions only."""
    x = 100 * np.sqrt(res[["har", "rv"]].dropna())
    past = pd.DataFrame({p: x.rv.rolling(250).quantile(p) for p in CUTS})
    level = lambda s, q: q.lt(s, axis=0).sum(axis=1)
    q = past.shift(1).dropna()
    days = pd.DataFrame({"forecast": level(x.har.loc[q.index], q), "actual": level(x.rv.loc[q.index], q)}).loc[TEST_START:]
    miss = (days.forecast - days.actual).abs()
    last = past.iloc[-1]
    return {
        "next": WEATHER[int((last < 100 * nxt.har ** 0.5).sum())], "limits": [r(v) for v in last],
        "exact_pct": r(100 * (miss == 0).mean(), 0), "within_one_pct": r(100 * (miss <= 1).mean(), 0),
        "days": [{"date": str(i.date()), "forecast": WEATHER[a], "actual": WEATHER[b], "forecast_sigma": r(x.har[i]), "actual_sigma": r(x.rv[i])}
                 for i, a, b in days.iloc[-250:].itertuples()],
    }


def asset(t):
    res, nxt, d, _ = run(t)
    as_of, sigma = d.index[-1], 100 * nxt.har ** 0.5
    test = res.loc[TEST_START:].dropna()
    past = 100 * np.sqrt(res.har.dropna().iloc[-250:])
    # main session -> full day factor, the same as in the backtest
    f, ret, _ = backtest.prepare(t)
    k = ret.abs().mean() * np.sqrt(np.pi / 2) / np.sqrt(f.har).mean()
    q = losses(res)
    chart = test.loc["2024":]
    # the backtest is frozen at the end of 2026: the key rate and dividends are not updated daily
    e, w, turn, rf = backtest.book(t, end="2026-12-29")
    dd = {m: r(backtest.stats(e[m], rf, w[m], turn[m])["max drawdown %"], 0) for m in ["buy and hold", "constant share", "har"]}
    return {
        "name": NAMES[t], "as_of": str(as_of.date()), "price": r(d.p_close.iloc[-1], 2), "sigma": r(sigma), "k": r(k, 4),
        "median": r(past.median()), "pct": r(100 * (past < sigma).mean(), 0),
        "covered": r(100 * (d.ret.reindex(test.index).abs() < np.sqrt(test.har)).mean(), 0),
        "days": [str(x.date()) for x in chart.index], "fact": [r(v) for v in 100 * np.sqrt(chart.rv)], "har": [r(v) for v in 100 * np.sqrt(chart.har)],
        "n": len(q), "qlike": {m: r(q[m].mean()) for m in MODELS},
        "weather": weather(res, nxt),
        "years": {int(y): {m: r(g[m].mean()) for m in MODELS} for y, g in q.groupby(q.index.year)}, "dd": dd,
    }


def live():
    h = read_history(moex.ROOT / "history" / "IMOEX_live.csv")
    rows = [{"as_of": str(x.as_of.date()), "made_at": x.made_at.strftime("%Y-%m-%d %H:%M"), "status": x.status,
             "target": None if pd.isna(x.target) else str(x.target.date()), "fact": r(100 * x.rv ** 0.5),
             **{m: r(100 * getattr(x, m) ** 0.5) for m in LIVE_MODELS}} for x in h.itertuples()]
    done = h[h[[f"qlike_{m}" for m in LIVE_MODELS]].notna().all(axis=1)]
    return {"rows": rows[::-1], "scored": len(done), "qlike": {m: r(done[f"qlike_{m}"].mean()) for m in LIVE_MODELS}}


def build():
    data = {"built": pd.Timestamp.now("Europe/Moscow").strftime("%Y-%m-%d %H:%M"), "models": MODELS,
            "assets": {t: asset(t) for t in NAMES}, "live": live()}
    last = data["live"]["rows"][0] if data["live"]["rows"] else None
    a = data["assets"]["IMOEX"]
    if last and last["as_of"] == a["as_of"]:
        if abs(last["har"] - a["sigma"]) > 0.002:
            print(f"the exchange revised its candles: recomputed {a['sigma']}, recorded {last['har']}; showing the recorded one")
        a["sigma"] = last["har"]
        a["weather"]["next"] = WEATHER[sum(v < a["sigma"] for v in a["weather"]["limits"])]
    own = {**data, "assets": {t: {k: v for k, v in x.items() if k != "weather"} for t, x in data["assets"].items()}}  # our page does not use it
    blob = json.dumps(own, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = (moex.ROOT / "site" / "template.html").read_text().replace("/*DATA*/null", blob)
    out = moex.ROOT / "site" / "index.html"
    for path, text in [(out.with_name("data.json"), json.dumps({"weather_scale": WEATHER, **data}, allow_nan=False)), (out, html)]:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)
    return data, out


if __name__ == "__main__":
    data, out = build()
    for t, a in data["assets"].items():
        print(t, {k: v for k, v in a.items() if k not in ("days", "fact", "har", "years", "weather")})
    print(data["live"], out, f"{out.stat().st_size // 1024} KB")
