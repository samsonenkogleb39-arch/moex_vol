"""HAR-X: HAR плюс доходность, RVI и ночной гэп. Общая для daily.py и ml.py."""
import numpy as np
import pandas as pd

import moex


def rvi_close(c):
    """RVI на 18:40: закрытие последней 10-минутной свечи основной сессии."""
    m = c.begin.dt.hour * 60 + c.begin.dt.minute
    c = c[(m >= 600) & (m <= 1110)]
    return c.groupby(c.begin.dt.normalize()).close.last().rename("rvi").rename_axis("day")


def rvi_var(days, close=None):
    """Дневная дисперсия из RVI; по умолчанию из data/RVI_daily.csv, пропуск не длиннее 5 сессий."""
    if close is None:
        close = pd.read_csv(moex.ROOT / "data" / "RVI_daily.csv", index_col=0, parse_dates=True).rvi
    return (close.reindex(days).ffill(limit=5) / 100) ** 2 / 252


def features(d, iv):
    """Всё известно в 18:40 дня t. Доходность и гэп - в единицах месячной волатильности."""
    s22 = np.sqrt(d.rv.rolling(22).mean())
    ret, gap = (d.ret / s22).clip(-5, 5), (d.gap / s22).clip(-5, 5)
    return pd.DataFrame({"RV день": np.log(d.rv), "RV неделя": np.log(d.rv.rolling(5).mean()), "RV месяц": 2 * np.log(s22),
                         "RVI": np.log(iv), "доходность": ret, "падение": ret.clip(upper=0), "гэп": gap, "|гэп|": gap.abs()})


def ols(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    valid, out = np.isfinite(X).all(1), np.full(len(X), np.nan)
    for i in range(len(X)):
        tr = np.flatnonzero(valid[:i])
        if len(tr) >= 500 and valid[i]:
            b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            out[i] = np.exp(X[i] @ b + ((y[tr] - X[tr] @ b) ** 2).sum() / (len(tr) - X.shape[1]) / 2)
    return out
