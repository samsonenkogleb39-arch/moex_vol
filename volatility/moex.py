"""Minute candles from the MOEX ISS API, cached in data/raw/<ticker>/<YYYY-MM>.csv.gz

    python -m volatility.moex IMOEX 2014-01-01 2026-12-30

MOEX uses a certificate issued by the Russian national CA. It is trusted only by this module's session.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CERT = ROOT / "certs" / "russian_trusted_root_ca_pem.crt"
BASE = "https://iss.moex.com/iss/engines/"
SECURITIES = {
    "IMOEX": "stock/markets/index/securities/IMOEX",
    "RVI": "stock/markets/index/securities/RVI",
    "SBER": "stock/markets/shares/boards/TQBR/securities/SBER",
    "GAZP": "stock/markets/shares/boards/TQBR/securities/GAZP",
}
INTERVAL = {"RVI": 10}  # minutes per candle; 1 for everything else


def session():
    s = requests.Session()
    s.trust_env = False  # otherwise REQUESTS_CA_BUNDLE could override the certificate
    s.verify = str(CERT)
    return s


def candles(s, path, start, end, interval=1):
    """All candles for a period; ISS returns pages of up to 500 rows."""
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
        # skip only if the file was written after the month had ended (with a day to spare)
        if f.exists() and pd.Timestamp(f.stat().st_mtime, unit="s") > m.end_time + pd.Timedelta("1D"):
            continue
        df = candles(s, SECURITIES[ticker], str(m.start_time.date()), str(m.end_time.date()),
                     INTERVAL.get(ticker, 1))
        if m.end_time < pd.Timestamp.now() or len(df):
            tmp = f.with_suffix(".tmp")  # write aside, then swap, so an interrupted run cannot corrupt the cache
            df.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(f)
        print(m, len(df), flush=True)


def load(ticker):
    files = sorted((ROOT / "data" / "raw" / ticker).glob("*.csv.gz"))
    df = pd.concat([pd.read_csv(f, parse_dates=["begin", "end"]) for f in files])
    return df.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)


if __name__ == "__main__":
    download(*sys.argv[1:4])
