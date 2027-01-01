"""Evening run: update the data, score past forecasts, record a new one, build the page.

    python -m volatility.daily

History: history/IMOEX_live.csv. A recorded forecast is never changed and nothing is backfilled:
a missed evening stays missing. Running it again is safe.
"""
import numpy as np
import pandas as pd

from . import moex
from .harx import features, ols, rvi_close, rvi_var
from .models import ewma, har, qlike
from .rv import daily, index_days_only

H = lambda h, m=0: pd.Timedelta(hours=h, minutes=m)
OPEN, READY, HOLIDAY_SURE = H(10), H(18, 55), H(21)  # Moscow time; ISS candles arrive with a delay
STOCKS = ["SBER", "GAZP"]  # shown on the page only, not recorded in the live history
# daily variances; the main forecast (sigma_pct) is har, the others are recorded for a fair comparison
MODELS = ["har", "har_x", "ewma_rv", "naive"]
COLS = ["as_of", "made_at", "sigma_pct", *MODELS, "target", "status", "rv", *(f"qlike_{m}" for m in MODELS)]
WAIT, DONE, BAD = "pending", "scored", "incomplete session"


def closed_sessions(c, now):
    """Daily table without today if the session is still open or its candles have not fully arrived."""
    d, today = daily(c), now.normalize()
    if today in d.index:
        last = c.begin[c.begin < today + H(18, 40)].max()
        if now < today + READY or last < today + H(18, 35):
            d = d.drop(today)
    return d


def score(h, d):
    """Fill in the actual value for forecasts whose target session (the first after as_of) has closed."""
    for i in h.index[h.status == WAIT]:
        later = d.index[d.index > h.at[i, "as_of"]]
        if len(later) == 0:
            continue
        t = later[0]
        h.at[i, "target"] = t
        h.at[i, "status"] = DONE if d.ok[t] else BAD
        if d.ok[t]:
            h.at[i, "rv"] = d.rv[t]
            for m in MODELS:
                h.at[i, f"qlike_{m}"] = qlike(d.rv[t], h.at[i, m])
    return h


def why_not(c, as_of, now):
    """Reason not to record a forecast if its target session may have already started; otherwise None."""
    today, clock = now.normalize(), now - now.normalize()
    if as_of == today or today.dayofweek > 4 or clock < OPEN:
        return None
    if clock < READY:
        return "the trading day is under way, too late to record a forecast for it"
    if (c.begin >= today).any():
        return "today's candles are incomplete, retry later"
    if clock < HOLIDAY_SURE:
        return "no candles for today: holiday or delay, retry after 21:00"
    return None


def har_x(d, rvi, rvi_days):
    """HAR-X forecast and a flag telling whether RVI for the last day is available up to the close."""
    day = d.index[-1]
    fresh = ((rvi.begin >= day + H(18, 20)) & (rvi.begin < day + H(18, 40))).any()
    # without a fresh RVI the previous value is used, at most 5 sessions old, as in the backtest
    X = features(d, rvi_var(d.index, rvi_days)).values
    return ols(X, np.r_[np.log(d.rv.values)[1:], np.nan])[-1], fresh


def step(d, c, rvi, rvi_days, h, now):
    """d: full daily table; c and rvi: candles of recent months; rvi_days: RVI at 18:40 by day."""
    h = score(h, d)
    d = d[d.ok]
    as_of, rv = d.index[-1], d.rv.values
    if (h.as_of == as_of).any():
        return h, f"forecast based on data up to {as_of.date()} is already recorded"
    if reason := why_not(c, as_of, now):
        return h, reason
    try:
        x, fresh = har_x(d, rvi, rvi_days)
    except Exception as e:
        print("HAR-X failed:", repr(e)[:200])
        x, fresh = np.nan, False
    if not fresh and as_of == now.normalize() and now - as_of < HOLIDAY_SURE:
        return h, "today's RVI has not arrived yet, retry after 21:00"
    f = {"har": har(rv)[0][-1], "har_x": x, "ewma_rv": ewma(rv)[-1], "naive": rv[-1]}
    if not all(np.isfinite(v) and v > 0 for k, v in f.items() if k != "har_x"):  # a HAR-X failure does not block the main forecast
        raise ValueError(f"bad forecast: {f}")
    row = {"as_of": as_of, "made_at": now.floor("min"), "sigma_pct": round(100 * f["har"] ** 0.5, 3), **f, "status": WAIT}
    h.loc[len(h)] = [row.get(k, pd.NaT if k == "target" else np.nan) for k in COLS]
    note = "" if fresh else " (RVI not fresh)"
    return h, f"recorded forecast for the session after {as_of.date()}: σ HAR {row['sigma_pct']}%, HAR-X {100 * x ** 0.5:.3f}%{note}"


def read_history(path):
    dates = ["as_of", "made_at", "target"]
    h = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    h = h.reindex(columns=COLS)  # older rows have empty cells for models added later
    h = h.astype({k: "float64" for k in COLS if k not in [*dates, "status"]} | {"status": "object"})
    for k in dates:
        h[k] = pd.to_datetime(h[k])
    return h


def save_csv(d, path, **kw):
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, **kw)
    tmp.replace(path)


def read_table(name):
    # round_trip: otherwise the last digits of old rows would change on every rewrite
    return pd.read_csv(moex.ROOT / "data" / f"{name}_daily.csv", index_col=0, parse_dates=True, float_precision="round_trip")


def recent(ticker, last_day, now):
    """Candles since the start of the previous month (or since the last day in the table after a longer break)."""
    start = min(now.to_period("M") - 1, last_day.to_period("M")).start_time
    moex.download(ticker, str(start.date()), str(now.date()))
    c = moex.load(ticker)
    return c[c.begin >= start], start


def update_table(ticker, now, index_days=None):
    """Append closed sessions to data/<ticker>_daily.csv. The full candle archive is not needed."""
    old = read_table(ticker)
    c, start = recent(ticker, old.index[-1], now)
    new = closed_sessions(c, now) if len(c) else old.iloc[:0]
    if len(new) == 0 and (old.index >= start).any():
        raise ValueError(f"{ticker}: the exchange returned no candles since {start.date()}")
    d = pd.concat([old[old.index < start], new])
    d = index_days_only(d, d.index if index_days is None else index_days)
    save_csv(d, moex.ROOT / "data" / f"{ticker}_daily.csv")
    return d, c


def update_rvi(now):
    old = read_table("RVI").rvi
    try:
        c, start = recent("RVI", old.index[-1], now)
        days = pd.concat([old[old.index < start], rvi_close(c)])
        save_csv(days, moex.ROOT / "data" / "RVI_daily.csv")
        return c, days
    except Exception as e:  # only HAR-X needs RVI, the main forecast does not
        print("RVI not updated:", repr(e)[:200])
        return pd.DataFrame({"begin": pd.to_datetime([])}), old


def refresh_page(index_days, now):
    """Daily tables of the stocks, then the page."""
    from . import page  # imported here so that an error in the page cannot block the forecast

    for t in STOCKS:
        try:
            update_table(t, now, index_days)
        except Exception as e:  # the page keeps the previous data of this stock with its date
            print(f"{t} not updated:", repr(e)[:200])
    data, _ = page.build()
    print("page built:", {t: f"{a['sigma']}% after {a['as_of']}" for t, a in data["assets"].items()})


def main():
    now = pd.Timestamp.now("Europe/Moscow").tz_localize(None)
    print(f"[{now:%Y-%m-%d %H:%M}] IMOEX", flush=True)
    d, c = update_table("IMOEX", now)
    rvi, rvi_days = update_rvi(now)
    path = moex.ROOT / "history" / "IMOEX_live.csv"
    path.parent.mkdir(exist_ok=True)
    h, msg = step(d, c, rvi, rvi_days, read_history(path), now)
    save_csv(h, path, index=False)
    print(msg)
    s = h[(h.status == DONE) & h[[f"qlike_{m}" for m in MODELS]].notna().all(axis=1)]  # days shared by all models
    if len(s):
        print(f"scored {len(s)}, mean QLIKE:", s[[f"qlike_{m}" for m in MODELS]].mean().round(3).to_dict())
    try:  # after the forecast is saved: a page failure does not affect the history
        refresh_page(d.index, now)
    except Exception as e:
        print("page not built:", repr(e)[:300])


if __name__ == "__main__":
    main()
