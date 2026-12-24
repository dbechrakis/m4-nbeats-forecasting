# N-BEATS on M4

[![Tests](https://github.com/dbechrakis/m4-nbeats-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/dbechrakis/m4-nbeats-forecasting/actions/workflows/ci.yml)

> **This project moved.** It now lives in [the forecasting repository](https://github.com/dbechrakis/aapl-forecasting-backtest/tree/main/m4), with its full history. This copy is no longer updated.

**When does deep learning beat classic forecasting?** N-BEATS written from scratch in PyTorch and scored on 53,000 series of the M4 competition, against all eight of its statistical benchmarks.

## Results

| Frequency | Series | N-BEATS (OWA) | Best benchmark (OWA) | Verdict |
|---|---:|---:|---|---|
| **Hourly** | 414 | **0.442** | Seasonal naive (0.628) | **30% better** |
| **Weekly** | 359 | **0.777** | Damped (0.919) | **15% better** |
| **Monthly** | 48,000 | **0.874** | Theta (0.908) | **4% better** |
| Daily | 4,227 | 1.001 | Comb (0.985) | No gain |

OWA is the official score. Lower is better, and below 1 beats the simple baseline.

![Hourly forecasts at the 25th, 50th and 75th percentile of N-BEATS error](outputs/hourly/example_forecasts.png)

95% prediction intervals, scored with MSIS (lower is better):

| Frequency | N-BEATS MSIS | Coverage | Best benchmark, same method | Lower MSIS (95% CI) |
|---|---:|---:|---|---|
| Hourly | 9.0 | 95.9% | Seasonal naive: 9.4 | 4% (−12% to 18%) |
| Weekly | 19.3 | 97.3% | Damped: 21.5 | 10% (1% to 19%) |
| Monthly | 8.4 | 94.5% | Theta: 8.9 | 6% (5% to 6%) |
| Daily | 33.6 | 94.3% | Comb: 31.9 | −5% (−10% to −2%) |

**Go deeper:** [Method, protocol and limits](DETAILS.md) · [Validation](VALIDATION.md) · [The project's new home](https://github.com/dbechrakis/aapl-forecasting-backtest/tree/main/m4)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT License. The M4 data belongs to the M4 competition organisers.
