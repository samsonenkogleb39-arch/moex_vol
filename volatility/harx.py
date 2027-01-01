"""HAR-X: HAR plus the daily return, the RVI index and the overnight gap."""
import numpy as np
import pandas as pd

from . import moex


def rvi_close(c):
    """RVI at 18:40: close of the last 10-minute candle of the main session."""
    m = c.begin.dt.hour * 60 + c.begin.dt.minute
    c = c[(m >= 600) & (m <= 1110)]
    return c.groupby(c.begin.dt.normalize()).close.last().rename("rvi").rename_axis("day")


def rvi_var(days, close=None):
    """Daily variance implied by RVI (data/RVI_daily.csv by default); gaps of up to 5 sessions are filled."""
    if close is None:
        close = pd.read_csv(moex.ROOT / "data" / "RVI_daily.csv", index_col=0, parse_dates=True).rvi
    return (close.reindex(days).ffill(limit=5) / 100) ** 2 / 252


def features(d, iv):
    """Everything is known at 18:40 on day t. Return and gap are in units of monthly volatility."""
    s22 = np.sqrt(d.rv.rolling(22).mean())
    ret, gap = (d.ret / s22).clip(-5, 5), (d.gap / s22).clip(-5, 5)
    return pd.DataFrame({"RV day": np.log(d.rv), "RV week": np.log(d.rv.rolling(5).mean()), "RV month": 2 * np.log(s22),
                         "RVI": np.log(iv), "return": ret, "negative return": ret.clip(upper=0), "gap": gap, "|gap|": gap.abs()})


def ols(X, y):
    """Forecast of RV_{t+1} from X_t: expanding-window OLS on log RV, re-estimated every day."""
    X = np.column_stack([np.ones(len(X)), X])
    valid, out = np.isfinite(X).all(1), np.full(len(X), np.nan)
    for i in range(len(X)):
        tr = np.flatnonzero(valid[:i])
        if len(tr) >= 500 and valid[i]:
            b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            out[i] = np.exp(X[i] @ b + ((y[tr] - X[tr] @ b) ** 2).sum() / (len(tr) - X.shape[1]) / 2)
    return out
