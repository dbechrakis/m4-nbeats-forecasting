# N-BEATS on M4: Global Deep Learning Forecasting in PyTorch

[![Tests](https://github.com/dbechrakis/m4-nbeats-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/dbechrakis/m4-nbeats-forecasting/actions/workflows/ci.yml)

> **This project moved.** It now lives in [`m4/` of the forecasting repository](https://github.com/dbechrakis/aapl-forecasting-backtest/tree/main/m4), next to the stock study, with its full history. This copy is no longer updated.

**When does deep learning actually beat classic forecasting?** A from-scratch PyTorch implementation of N-BEATS (Oreshkin et al., ICLR 2020), trained as one global model per frequency on 53,000 series of the M4 competition and scored with the official metric against all eight M4 statistical benchmarks.

## Results

| Frequency | Series | N-BEATS (OWA) | Best benchmark (OWA) | Verdict |
|---|---:|---:|---|---|
| **Hourly** | 414 | **0.442** | Seasonal naive (0.628) | **30% better** |
| **Weekly** | 359 | **0.777** | Damped (0.919) | **15% better** |
| **Monthly** | 48,000 | **0.874** | Theta (0.908) | **4% better** |
| Daily | 4,227 | 1.001 | Comb (0.985) | No gain |

OWA is the official M4 score. Lower is better, and below 1 beats the Naive2 baseline. The best benchmark is picked with hindsight, which makes the comparison harder for N-BEATS, not easier.

- **Hourly:** one network learns daily cycles shared across hundreds of series and cuts sMAPE from 13.9 to 9.2.
- **Weekly:** the gain holds on only 359 series. Against Theta alone it looked like 20%, which is why the full benchmark set matters.
- **Monthly:** the largest set, and a small but certain gain. The ensemble has the lower error on 55% of the series, so on a single series it is close to a coin toss.
- **Daily:** deep learning loses. Many daily series move close to a random walk, and 37% of them are financial. The same lesson as my [AAPL backtest](https://github.com/dbechrakis/aapl-forecasting-backtest): when the future is near unpredictable, a flexible model has nothing to learn.

![Hourly forecasts at the 25th, 50th and 75th percentile of N-BEATS error](outputs/hourly/example_forecasts.png)

## Prediction intervals

M4 also scored 95% intervals, with a measure (MSIS, lower is better) that adds the width and a penalty for each value outside. The widths here come from each model's errors on the validation horizon (split conformal), so nothing was retrained.

| Frequency | N-BEATS MSIS | Coverage | Best benchmark, same method | Lower MSIS (95% CI) |
|---|---:|---:|---|---|
| Hourly | 9.0 | 95.9% | Seasonal naive: 9.4 | 4% (−12% to 18%) |
| Weekly | 19.3 | 97.3% | Damped: 21.5 | 10% (1% to 19%) |
| Monthly | 8.4 | 94.5% | Theta: 8.9 | 6% (5% to 6%) |
| Daily | 33.6 | 94.3% | Comb: 31.9 | −5% (−10% to −2%) |

The intervals hold close to 95% on the test horizon. They also temper the result above: on hourly data the 30% better point forecast shrinks to a gain that could be zero. The N-BEATS intervals are 13% narrower, but a few series land far outside them: 4 of the 414 series cause 41% of its penalty.

## Protocol

- **Pinned data:** the official M4 files, verified by SHA-256.
- **No test leakage:** the last horizon of each training series is the validation set, and the official test horizon is forecast once.
- **Ensemble of 6:** generic and interpretable architectures at three lookbacks, combined by the median.
- **Bootstrap intervals** over series for every gain.

The paper trains 180 networks per frequency on GPUs. This trains 6, in about 3 hours for all four frequencies on a 4-core CPU, aiming for a faithful, inspectable implementation rather than the leaderboard.

**Stack:** Python · PyTorch · NumPy · pandas · Matplotlib · GitHub Actions

## Run it

```bash
python -m pip install -r requirements.txt
make data && make train && make evaluate   # several hours on CPU, most of them for Monthly
make check                                 # lint, tests, evidence
```

## Limits

Four of the six M4 frequencies (53,000 of 100,000 series). Quarterly and Yearly are not covered. The intervals have the same relative width for every series of a frequency. Holt, Damped, SES and Theta are fitted by grid search, so they can differ slightly from the official R reference.

## Go deeper

[Full write-up with per-frequency tables](DETAILS.md) · [Hourly](outputs/hourly/) · [Weekly](outputs/weekly/) · [Monthly](outputs/monthly/) · [Daily](outputs/daily/) · [Validation](VALIDATION.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT License. The M4 data belongs to the M4 competition organisers.
