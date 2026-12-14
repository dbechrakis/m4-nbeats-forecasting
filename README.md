# N-BEATS on M4: Global Deep Learning Forecasting in PyTorch

**When does deep learning actually beat classic forecasting?** A from-scratch PyTorch implementation of N-BEATS (Oreshkin et al., ICLR 2020), trained as one global model per frequency on 5,000 series of the M4 competition and scored with the official metric against all eight M4 statistical benchmarks.

## Results

| Frequency | Series | N-BEATS (OWA) | Best benchmark (OWA) | Verdict |
|---|---:|---:|---|---|
| **Hourly** | 414 | **0.442** | Seasonal naive (0.628) | **30% better** |
| **Weekly** | 359 | **0.777** | Damped (0.919) | **15% better** |
| Daily | 4,227 | 1.001 | Comb (0.985) | No gain |

OWA is the official M4 score. Lower is better, and below 1 beats the Naive2 baseline. The best benchmark is picked with hindsight, which makes the comparison harder for N-BEATS, not easier.

- **Hourly:** one network learns daily cycles shared across hundreds of series and cuts sMAPE from 13.9 to 9.2.
- **Weekly:** the gain holds on only 359 series. Against Theta alone it looked like 20%, which is why the full benchmark set matters.
- **Daily:** deep learning loses. Many daily series move close to a random walk, and 37% of them are financial. The same lesson as my [AAPL backtest](https://github.com/dbechrakis/aapl-forecasting-backtest): when the future is near unpredictable, a flexible model has nothing to learn.

![Hourly forecasts at the 25th, 50th and 75th percentile of N-BEATS error](outputs/hourly/example_forecasts.png)

## Protocol

- **Pinned data:** the official M4 files, verified by SHA-256.
- **No test leakage:** the last horizon of each training series is the validation set, and the official test horizon is forecast once.
- **Ensemble of 6:** generic and interpretable architectures at three lookbacks, combined by the median.
- **Bootstrap intervals** over series for every gain.

The paper trains 180 networks per frequency on GPUs. This trains 6 on a 4-core CPU in about 2 hours, aiming for a faithful, inspectable implementation rather than the leaderboard.

**Stack:** Python · PyTorch · NumPy · pandas · Matplotlib · GitHub Actions

## Run it

```bash
python -m pip install -r requirements.txt
make data && make train && make evaluate   # about 1 to 2 hours on CPU
make check                                 # lint, tests, evidence
```

## Limits

Three of the six M4 frequencies (5,000 of 100,000 series). Point forecasts only. Holt, Damped, SES and Theta are fitted by grid search, so they can differ slightly from the official R reference.

## Go deeper

[Full write-up with per-frequency tables](DETAILS.md) · [Hourly](outputs/hourly/) · [Weekly](outputs/weekly/) · [Daily](outputs/daily/) · [Validation](VALIDATION.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT License. The M4 data belongs to the M4 competition organisers.
