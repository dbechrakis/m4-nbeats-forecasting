> The full technical write-up. It was the README until 2026-12-14 and moved here so the README can stay short. Nothing was removed.

# N-BEATS on M4 Hourly, Weekly, Monthly and Daily: Global Deep Learning Forecasting in PyTorch

A from-scratch PyTorch implementation of **N-BEATS** (Oreshkin et al., ICLR 2020), with generic and interpretable trend/seasonality architectures. It is trained as one global model per frequency on the **M4 competition** Hourly (414 series), Weekly (359), Monthly (48,000) and Daily (4,227) data, and scored with the official sMAPE, MASE and OWA against the competition's eight statistical benchmarks: Naive, Seasonal naive, Naive2, SES, Holt, Damped, Comb and Theta.

## Results on the official M4 test horizon

OWA is the official M4 score relative to Naive2 (lower is better; below 1 beats Naive2). The "best benchmark" is the benchmark with the lowest test OWA. Picking it with hindsight makes the comparison harder for N-BEATS, not easier.

| Frequency | Series × horizon | N-BEATS ensemble OWA | Best benchmark (OWA) | OWA gain, 95% bootstrap CI | Series where N-BEATS has lower sMAPE |
|---|---|---:|---|---|---:|
| **Hourly** | 414 × 48 | **0.442** | Seasonal naive (0.628) | **0.15 to 0.23** | 72% |
| **Weekly** | 359 × 13 | **0.777** | Damped (0.919) | **0.08 to 0.21** | 63% |
| **Monthly** | 48,000 × 18 | **0.874** | Theta (0.908) | **0.031 to 0.037** | 55% |
| Daily | 4,227 × 14 | 1.001 | Comb (0.985) | −0.034 to 0.001 (no gain) | 41% |

**Where deep learning earns its keep, and where it does not:**

- **Hourly:** a single global network learns daily cycles shared across hundreds of series. That beats the strongest per-series benchmark by 30% in OWA (sMAPE 9.2 vs 13.9).
- **Weekly:** the gain holds on a much smaller dataset (359 series), 15% in OWA over Damped trend, the strongest benchmark here. Against Theta alone it looked like 20%, which is why the full benchmark set matters. Ensembling matters here: the six members' validation sMAPE ranges from 6.9 to 8.2.
- **Monthly:** the ensemble is 4% better in OWA than Theta, the strongest benchmark here. With 48,000 series the interval is narrow, so the gain is real but small: sMAPE 12.85 against 13.02 and MASE 0.91 against 0.97. It has the lower sMAPE on 55% of the series. The interpretable members alone (0.876) beat the generic ones (0.883).
- **Daily:** N-BEATS does not beat the statistical benchmarks. Comb, the mean of SES, Holt and Damped, is best (OWA 0.985), ahead of the full ensemble (1.001) and of its generic members alone (0.994). The ensemble's gain over Comb has a bootstrap interval of −0.034 to 0.001. Many M4 daily series behave close to a random walk; 37% of them are financial series. The networks' validation curves peaked early: the interpretable members' best step was 750–1,000 of 3,000, a sign they were fitting noise. This is the same conclusion as my [AAPL backtest](https://github.com/dbechrakis/aapl-forecasting-backtest): when the future is close to unpredictable, a flexible model has nothing to learn.

| Hourly method | sMAPE | MASE | OWA |
|---|---:|---:|---:|
| **N-BEATS ensemble (median of 6)** | **9.22** | **0.918** | **0.442** |
| N-BEATS interpretable only (3) | 9.66 | 0.933 | 0.457 |
| N-BEATS generic only (3) | 9.40 | 1.024 | 0.469 |
| Seasonal naive | 13.91 | 1.193 | 0.628 |
| SES | 18.09 | 2.384 | 0.990 |
| Naive2 | 18.38 | 2.395 | 1.000 |
| Theta | 18.13 | 2.454 | 1.006 |
| Damped | 19.44 | 2.990 | 1.153 |
| Comb | 24.61 | 4.628 | 1.636 |
| Holt | 36.56 | 9.494 | 2.977 |

![Hourly forecasts at the 25th, 50th and 75th percentile of N-BEATS error](outputs/hourly/example_forecasts.png)

Full tables and per-member training curves: [Hourly](outputs/hourly/) · [Weekly](outputs/weekly/) · [Monthly](outputs/monthly/) · [Daily](outputs/daily/). Each folder has `metrics.csv`, `summary.json` and a `members/` folder with each network's validation and test forecasts and its validation curve. The Monthly forecasts of the single networks and of the benchmarks take about 90 MB, so only the forecasts of the ensemble are committed there (`ensemble.npz`).

### Prediction intervals

`scripts/intervals.py` builds a 95% interval around each point forecast and scores it with MSIS, the interval score of the M4 competition.

- **Method.** For each forecast step, the half width is the 95% quantile, over all series of the frequency, of the absolute validation error divided by the series' MASE scale (split conformal prediction with the finite-sample correction). On the test horizon the scale uses the full training series. The best point benchmark of each frequency gets the same treatment, so the comparison is about the forecasts and not the interval method. M4's own interval benchmark, Naive with random-walk errors, is scored as well.
- **Coverage** is close to the nominal 95%: hourly 95.9%, weekly 97.3%, monthly 94.5%, daily 94.3%. The networks were stopped early on the same validation horizon, which makes their validation errors slightly too small, and the test horizon comes later in time. So the guarantee of the method is approximate here.
- **Against M4's Naive interval** the ensemble's MSIS is 87% lower on hourly, 27% lower on weekly, 32% lower on monthly and 3% higher on daily data, where the 95% interval of the difference includes zero.
- **Why the hourly gain shrinks.** MSIS is width plus penalty. The ensemble has 5.7 + 3.3 and the seasonal naive 6.5 + 2.8. The four worst of the 414 series cause 41% of the ensemble's penalty.
- **Limit.** Every series of a frequency gets the same width relative to its scale. A series whose noise grows or calms down is covered too little or too much. Coverage holds on average over series and not for each one.

Full numbers are in `outputs/<frequency>/intervals.json`.

### How these numbers relate to the published N-BEATS

The paper trains 180 networks per frequency, with longer schedules, on GPUs. This repository trains 6 per frequency on a 4-core CPU, about 4–13 minutes each for Hourly, Weekly and Daily, roughly 2 hours in total. The Monthly networks took 30–34 minutes each on one core, four at a time, about 1 hour in total. The aim is a faithful, inspectable implementation with an honest protocol, not a reproduction of the paper's leaderboard numbers. One Hourly member was still improving at its final step, so longer training would likely help there.

**Stack:** Python · PyTorch · NumPy · pandas · Matplotlib · GitHub Actions

## Protocol

- **Data:** the official M4 train/test files, SHA-256 pinned ([`data.py`](src/deepforecast/data.py)).
- **Benchmarks:** Naive, Seasonal naive, Naive2, SES, Holt, Damped, Comb (the mean of SES, Holt and Damped) and Theta, following the [M4 reference R code](https://github.com/Mcompetitions/M4-methods/blob/master/Benchmarks%20and%20Evaluation.R). That code applies a 90% autocorrelation seasonality test and, if it passes, classical multiplicative decomposition. Naive, Seasonal naive and Naive2 are deterministic and follow it exactly. SES, Holt, Damped and Theta pick their smoothing parameters by grid search rather than R's likelihood optimiser, so they can differ slightly from the reference.
- **No test leakage:**
  - The last horizon of every training series is held out as validation.
  - Each network keeps the weights with the best validation sMAPE.
  - The official test horizon is forecast once.
- **Ensemble:** 6 networks (generic and interpretable × lookbacks of 2, 3 and 5 horizons), combined by the median.
- **Scale-free training:** each window is divided by the maximum of its lookback, so one network serves series whose levels differ by orders of magnitude.

## Run

```bash
python -m pip install -r requirements.txt
make data       # pinned M4 downloads
make train      # ensemble members per frequency (one after the other: several hours on CPU)
make evaluate   # metrics, OWA, bootstrap intervals, figures
make check      # lint + tests + evidence check
```

## Repository structure

```text
src/deepforecast/
├── data.py        # Pinned M4 downloads, loading, validation split
├── metrics.py     # sMAPE, MASE, OWA (M4 definitions)
├── intervals.py   # 95% intervals, MSIS and coverage
├── baselines.py   # Naive, Seasonal naive, Naive2, SES, Theta with the M4 seasonality test
├── nbeats.py      # Generic and interpretable (trend / seasonality) N-BEATS
└── training.py    # Global window sampler, scale-free training, best-validation weights
scripts/           # download_data, train_nbeats, evaluate
tests/             # metrics, benchmarks, windows/leakage, model shapes, a learning check
outputs/<freq>/    # metrics, summaries, figures, per-member forecasts and curves
```

## Limitations

- Holt and Damped are fitted by grid search on one-step squared error, like SES and Theta here, not by the likelihood optimiser of the M4 reference R code, so their scores can differ slightly from the published benchmarks. The published M4 submissions are not compared.
- Four of the six M4 frequencies. Hourly, Weekly, Monthly and Daily hold 53,000 of the 100,000 M4 series. Yearly and Quarterly are not covered, so no claim here applies to them or to the full M4 leaderboard.
- 6 networks per frequency and CPU-length training: smaller than the published ensemble.
- One test horizon per series, as in M4. The bootstrap intervals resample series, not time.
- No exogenous inputs. The prediction intervals are built around the point forecasts; the networks do not predict a distribution.

## Author

**Dimitris Bechrakis** — MSc Data Science, The American College of Greece. Code under the MIT license in `LICENSE`; the M4 data belong to the M4 competition organisers.
