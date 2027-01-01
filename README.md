# MOEX Volatility Forecast

[![Daily forecast](https://github.com/samsonenkogleb39-arch/moex_vol/actions/workflows/daily.yml/badge.svg)](https://github.com/samsonenkogleb39-arch/moex_vol/actions/workflows/daily.yml)

**How much will the Russian stock market move next session?** This project forecasts the volatility of the MOEX Russia Index (IMOEX), Sberbank and Gazprom, records the index forecast before each session and later checks it against what actually happened.

### → [Open the live site](https://samsonenkogleb39-arch.github.io/moex_vol/)

Everything runs on GitHub Actions: no server and no manual steps.

## Where to look

| I want to see… | Go to |
|---|---|
| The current forecast and position calculator | [Live site](https://samsonenkogleb39-arch.github.io/moex_vol/) |
| The same numbers as JSON, for other websites | [`data.json`](https://samsonenkogleb39-arch.github.io/moex_vol/data.json) |
| Every recorded forecast and its outcome | [`history/IMOEX_live.csv`](history/IMOEX_live.csv) |
| The main model (HAR) | [`volatility/models.py`](volatility/models.py) |
| What runs every day | [`volatility/daily.py`](volatility/daily.py) |
| Model comparisons | [Results](#results) |

## How it works

```mermaid
flowchart LR
    A[MOEX ISS API<br>1-minute candles] --> B[Realized volatility<br>per day]
    B --> C[HAR and HAR-X<br>forecasts]
    C --> D[Recorded<br>forecast history]
    D --> E[Website]
    B -->|score past forecasts| D
```

1. **Data.** Minute candles are downloaded from the public Moscow Exchange API.
2. **Target.** Realized variance is the sum of squared 5-minute log returns from 10:05 to 18:40 Moscow time. The overnight gap is stored separately.
3. **Model.** HAR predicts the next session from volatility over the last day, week and month. HAR-X adds the daily return, the RVI volatility index and the overnight gap.
4. **Record.** The forecast is saved before the session opens and is never edited or backfilled.
5. **Score.** After the session closes, the forecast is compared with the actual value.

Runs are scheduled for 08:30, 19:15, 21:15 and 23:15 Moscow time. GitHub may start them late, and repeated runs are safe.

## Repository structure

```text
volatility/              main package
├── moex.py              download candles from the exchange
├── rv.py                turn candles into daily realized volatility
├── models.py            naive, EWMA and HAR models, QLIKE loss, Diebold-Mariano test
├── harx.py              HAR-X model
├── daily.py             daily run: update, score, forecast, build the site
├── page.py              fill the site template with numbers
├── compare.py           compare models on any ticker
└── backtest.py          position sizing backtest
research/                experiments, not part of the daily run
├── garch_rvi.py         GARCH, GJR-GARCH and the RVI index
└── lightgbm_shap.py     LightGBM with SHAP
site/template.html       website layout and text
data/                    daily tables: volatility, prices, RVI, key rate
history/                 recorded live forecasts
certs/                   certificate required to connect to the exchange
.github/workflows/       schedule
```

To understand the code, read `moex.py` → `rv.py` → `models.py` → `daily.py`.

## Results

Walk-forward test, 2018–2026. Each forecast uses only data available before the session. The metric is QLIKE loss: **lower is better**.

| Model | IMOEX | Sberbank | Gazprom |
|---|---:|---:|---:|
| Naive (same as today) | 0.287 | 0.262 | 0.492 |
| EWMA | 0.336 | 0.323 | 0.464 |
| GARCH(1,1) | 0.294 | – | – |
| GJR-GARCH | 0.291 | – | – |
| RVI, calibrated | 0.365 | – | – |
| LightGBM | 0.218 | – | – |
| **HAR** (main) | 0.224 | 0.204 | 0.399 |
| **HAR-X** (candidate) | **0.206** | **0.186** | **0.376** |

- HAR-X is significantly better than HAR on IMOEX and Sberbank (Diebold-Mariano −3.37 and −3.88), but not on Gazprom (−1.61).
- New data helps more than a complex model: LightGBM does not beat the linear HAR-X on the same features.
- HAR stays the main model until HAR-X proves itself on live forecasts.

**Position sizing.** Holding more when forecast volatility is low and less when it is high (10% target, 0.05% costs) reduced the maximum drawdown:

| | Buy and hold | Constant share* | HAR sizing |
|---|---:|---:|---:|
| IMOEX | −55% | −36% | −21% |
| Sberbank | −74% | −41% | −17% |
| Gazprom | −75% | −22% | −17% |

*\* Same average share as HAR, without daily changes.*

An improvement in the Sharpe ratio is **not** statistically proven.

## Limitations

- The forecast is about the size of the move, not its direction.
- Sudden shocks such as 24 February 2022 cannot be predicted from past prices.
- It covers the main session only, not the overnight gap or the evening session.
- Several models were compared on the same test period, so only the live history can confirm the ranking.

## Run it locally

```bash
pip install -r requirements.txt
python -m volatility.daily                       # update data, forecast, build site/index.html
python -m volatility.compare IMOEX SBER GAZP     # model comparison
python -m volatility.backtest                    # position sizing
```

The research scripts need extra packages, and `garch_rvi` also needs the RVI candle archive:

```bash
pip install -r requirements-research.txt
python -m volatility.moex RVI 2013-12-01 2026-12-30
python -m research.garch_rvi IMOEX
python -m research.lightgbm_shap IMOEX
```

---

Data: Moscow Exchange (ISS). Student project, not investment advice.
