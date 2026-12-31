"""Загрузчик минутных свечей MOEX ISS. Кэш: data/raw/<тикер>/<YYYY-MM>.csv.gz

python3 moex.py IMOEX 2014-01-01 2026-12-30
Корневому сертификату Минцифры доверяет только сессия этого модуля.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).parent
CERT = ROOT / "certs" / "russian_trusted_root_ca_pem.crt"
BASE = "https://iss.moex.com/iss/engines/"
SECURITIES = {
    "IMOEX": "stock/markets/index/securities/IMOEX",
    "RVI": "stock/markets/index/securities/RVI",
    "SBER": "stock/markets/shares/boards/TQBR/securities/SBER",
    "GAZP": "stock/markets/shares/boards/TQBR/securities/GAZP",
}
INTERVAL = {"RVI": 10}  # минут в свече; для остальных 1


def session():
    s = requests.Session()
    s.trust_env = False  # иначе REQUESTS_CA_BUNDLE может подменить сертификат
    s.verify = str(CERT)
    return s


def candles(s, path, start, end, interval=1):
    """Все свечи за период; ISS отдаёт страницами до 500 строк."""
    rows, cols = [], None
    while True:
        params = {"iss.meta": "off", "interval": interval, "from": start,
                  "till": end, "start": len(rows)}
        for attempt in range(5):
            try:
                r = s.get(BASE + path + "/candles.json", params=params, timeout=40)
                r.raise_for_status()
                page = r.json()["candles"]
                break
            except requests.exceptions.SSLError:
                raise
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        cols = page["columns"]
        if not page["data"]:
            return pd.DataFrame(rows, columns=cols)
        rows += page["data"]
        time.sleep(0.05)


def download(ticker, start, end):
    s = session()
    out = ROOT / "data" / "raw" / ticker
    out.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    for m in months:
        f = out / f"{m}.csv.gz"
        # пропускаем, только если файл записан уже после конца месяца (сутки запаса)
        if f.exists() and pd.Timestamp(f.stat().st_mtime, unit="s") > m.end_time + pd.Timedelta("1D"):
            continue
        df = candles(s, SECURITIES[ticker], str(m.start_time.date()), str(m.end_time.date()),
                     INTERVAL.get(ticker, 1))
        if m.end_time < pd.Timestamp.now() or len(df):
            tmp = f.with_suffix(".tmp")  # пишем рядом и подменяем, чтобы обрыв не испортил кэш
            df.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(f)
        print(m, len(df), flush=True)


def load(ticker):
    files = sorted((ROOT / "data" / "raw" / ticker).glob("*.csv.gz"))
    df = pd.concat([pd.read_csv(f, parse_dates=["begin", "end"]) for f in files])
    return df.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)


if __name__ == "__main__":
    download(*sys.argv[1:4])
