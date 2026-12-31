"""Вечерний прогноз: обновить данные, сверить прошлые прогнозы с фактом, записать новый, собрать страницу.

    .venv/bin/python daily.py

История: history/<тикер>_live.csv. Записанный прогноз не меняется, задним числом прогнозы
не добавляются: пропущенный вечер остаётся пропуском. Повторный запуск безопасен.
"""
import numpy as np
import pandas as pd

import moex
from baseline import ewma, har, qlike
from harx import features, ols, rvi_close, rvi_var
from rv import daily, index_days_only

H = lambda h, m=0: pd.Timedelta(hours=h, minutes=m)
OPEN, READY, HOLIDAY_SURE = H(10), H(18, 55), H(21)  # МСК; свечи ISS приходят с задержкой
# дневные дисперсии; основной прогноз (sigma_pct) - har, остальные пишем для честного сравнения
STOCKS = ["SBER", "GAZP"]  # только для страницы, в живую историю не пишутся
MODELS = ["har", "har_x", "ewma_rv", "naive"]
COLS = ["as_of", "made_at", "sigma_pct", *MODELS, "target", "status", "rv", *(f"qlike_{m}" for m in MODELS)]
WAIT, DONE, BAD = "ждём", "сверен", "сессия неполная"


def closed_sessions(c, now):
    """Дневная таблица без сегодняшнего дня, если его сессия ещё не закрыта или свечи не дошли."""
    d, today = daily(c), now.normalize()
    if today in d.index:
        last = c.begin[c.begin < today + H(18, 40)].max()
        if now < today + READY or last < today + H(18, 35):
            d = d.drop(today)
    return d


def score(h, d):
    """Факт для прогнозов, чья целевая сессия (первая после as_of) уже закрылась."""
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
    """Причина не писать прогноз, если целевая сессия могла уже начаться; иначе None."""
    today, clock = now.normalize(), now - now.normalize()
    if as_of == today or today.dayofweek > 4 or clock < OPEN:
        return None
    if clock < READY:
        return "идёт торговый день, прогноз на него уже поздно писать"
    if (c.begin >= today).any():
        return "сегодняшние свечи ещё не полные, нужен повтор позже"
    if clock < HOLIDAY_SURE:
        return "свечей за сегодня нет: праздник или задержка, повтор после 21:00"
    return None


def har_x(d, rvi, rvi_days):
    """Прогноз HAR-X и признак, что RVI за последний день дошёл до закрытия сессии."""
    day = d.index[-1]
    fresh = ((rvi.begin >= day + H(18, 20)) & (rvi.begin < day + H(18, 40))).any()
    # без свежего RVI берётся прошлое значение, не старше 5 сессий, как в бэктесте
    X = features(d, rvi_var(d.index, rvi_days)).values
    return ols(X, np.r_[np.log(d.rv.values)[1:], np.nan])[-1], fresh


def step(d, c, rvi, rvi_days, h, now):
    """d: вся дневная таблица; c и rvi: свечи последних месяцев; rvi_days: RVI на 18:40 по дням."""
    h = score(h, d)
    d = d[d.ok]
    as_of, rv = d.index[-1], d.rv.values
    if (h.as_of == as_of).any():
        return h, f"прогноз по данным на {as_of.date()} уже записан"
    if reason := why_not(c, as_of, now):
        return h, reason
    try:
        x, fresh = har_x(d, rvi, rvi_days)
    except Exception as e:
        print("HAR-X не посчиталась:", repr(e)[:200])
        x, fresh = np.nan, False
    if not fresh and as_of == now.normalize() and now - as_of < HOLIDAY_SURE:
        return h, "RVI за сегодня ещё не дошёл, повтор после 21:00"
    f = {"har": har(rv)[0][-1], "har_x": x, "ewma_rv": ewma(rv)[-1], "naive": rv[-1]}
    if not all(np.isfinite(v) and v > 0 for k, v in f.items() if k != "har_x"):  # сбой HAR-X не мешает основному
        raise ValueError(f"плохой прогноз: {f}")
    row = {"as_of": as_of, "made_at": now.floor("min"), "sigma_pct": round(100 * f["har"] ** 0.5, 3), **f, "status": WAIT}
    h.loc[len(h)] = [row.get(k, pd.NaT if k == "target" else np.nan) for k in COLS]
    note = "" if fresh else " (RVI не свежий)"
    return h, f"записан прогноз на сессию после {as_of.date()}: σ HAR {row['sigma_pct']}%, HAR-X {100 * x ** 0.5:.3f}%{note}"


def read_history(path):
    dates = ["as_of", "made_at", "target"]
    h = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    h = h.reindex(columns=COLS)  # столбцы новых моделей у старых строк пустые
    h = h.astype({k: "float64" for k in COLS if k not in [*dates, "status"]} | {"status": "object"})
    for k in dates:
        h[k] = pd.to_datetime(h[k])
    return h


def save_csv(d, path, **kw):
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, **kw)
    tmp.replace(path)


def read_table(name):
    # round_trip: иначе при каждой перезаписи менялись бы последние знаки старых строк
    return pd.read_csv(moex.ROOT / "data" / f"{name}_daily.csv", index_col=0, parse_dates=True, float_precision="round_trip")


def recent(ticker, last_day, now):
    """Свечи с начала прошлого месяца (или с последнего дня таблицы, если перерыв был дольше)."""
    start = min(now.to_period("M") - 1, last_day.to_period("M")).start_time
    moex.download(ticker, str(start.date()), str(now.date()))
    c = moex.load(ticker)
    return c[c.begin >= start], start


def update_table(ticker, now, index_days=None):
    """Дописать закрытые сессии в data/<тикер>_daily.csv. Полный архив свечей для этого не нужен."""
    old = read_table(ticker)
    c, start = recent(ticker, old.index[-1], now)
    new = closed_sessions(c, now) if len(c) else old.iloc[:0]
    if len(new) == 0 and (old.index >= start).any():
        raise ValueError(f"{ticker}: биржа не отдала свечи с {start.date()}")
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
    except Exception as e:  # RVI нужен только HAR-X, основной прогноз от него не зависит
        print("RVI не обновился:", repr(e)[:200])
        return pd.DataFrame({"begin": pd.to_datetime([])}), old


def refresh_page(index_days, now):
    """Дневные таблицы акций и локальная страница."""
    import page  # здесь, чтобы ошибка в странице не мешала прогнозу

    for t in STOCKS:
        try:
            update_table(t, now, index_days)
        except Exception as e:  # на странице останутся прежние данные этой акции с их датой
            print(f"{t} не обновился:", repr(e)[:200])
    data, _ = page.build()
    print("страница собрана:", {t: f"{a['sigma']}% после {a['as_of']}" for t, a in data["assets"].items()})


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
    s = h[(h.status == DONE) & h[[f"qlike_{m}" for m in MODELS]].notna().all(axis=1)]  # общие дни всех моделей
    if len(s):
        print(f"сверено {len(s)}, средний QLIKE:", s[[f"qlike_{m}" for m in MODELS]].mean().round(3).to_dict())
    try:  # после записи прогноза: сбой страницы на историю не влияет
        refresh_page(d.index, now)
    except Exception as e:
        print("страница не собрана:", repr(e)[:300])


if __name__ == "__main__":
    main()
