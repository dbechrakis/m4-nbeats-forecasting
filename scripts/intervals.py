"""Score 95% prediction intervals on the official M4 test horizon.

    python scripts/intervals.py --frequency Hourly

The interval widths come from each method's errors on the validation horizon, so nothing is retrained and the
test values are used only for the score. Writes outputs/<frequency>/intervals.json.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from deepforecast.baselines import BENCHMARKS
from deepforecast.data import FREQUENCIES, load, validation_split
from deepforecast.intervals import around, conformal_width, coverage, msis, naive_interval, scales


ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE = "N-BEATS ensemble (median)"
OFFICIAL = "Naive (M4 benchmark)"


def benchmark_forecasts(name: str, histories: list[np.ndarray], horizon: int, season: int) -> np.ndarray:
    with ProcessPoolExecutor() as pool:
        n = len(histories)
        return np.stack(list(pool.map(BENCHMARKS[name], histories, [horizon] * n, [season] * n, chunksize=32)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True, choices=list(FREQUENCIES))
    args = parser.parse_args()
    dataset = load(args.frequency, ROOT / "data" / "raw")
    out = ROOT / "outputs" / args.frequency.lower()
    histories, held_out = validation_split(dataset)
    members = [np.load(path) for path in sorted((out / "members").glob("*.npz"))]
    rival = json.loads((out / "summary.json").read_text())["best_benchmark"]

    before, now = scales(histories, dataset.season), scales(dataset.train, dataset.season)
    forecasts = {  # on the validation horizon, on the test horizon
        ENSEMBLE: tuple(np.median(np.stack([m[split] for m in members]), axis=0) for split in ("validation", "test")),
        rival: (
            benchmark_forecasts(rival, histories, dataset.horizon, dataset.season),
            np.load(out / "benchmarks.npz")[rival],
        ),
    }
    intervals = {
        name: around(test, conformal_width(held_out, validation, before), now)
        for name, (validation, test) in forecasts.items()
    }
    intervals[OFFICIAL] = naive_interval(dataset.train, dataset.horizon)

    scores = {name: msis(dataset.test, *limits, now) for name, limits in intervals.items()}
    rng = np.random.default_rng(0)
    draws = rng.integers(len(now), size=(2000, len(now)))
    result = {"frequency": args.frequency, "level": 0.95, "best_point_benchmark": rival, "methods": {}}
    for name, limits in intervals.items():
        inside = coverage(dataset.test, *limits)
        width = (limits[1] - limits[0]).mean(axis=1) / now
        penalty = scores[name] - width
        result["methods"][name] = {
            "msis": float(scores[name].mean()),
            "coverage": float(inside.mean()),
            "coverage_95ci": [float(v) for v in np.percentile(inside[draws].mean(axis=1), [2.5, 97.5])],
            "msis_from_width": float(width.mean()),
            "share_of_penalty_from_worst_1pct_of_series": float(np.sort(penalty)[-(len(now) // 100):].sum() / penalty.sum()),
        }
    for name in (rival, OFFICIAL):
        change = 1 - scores[ENSEMBLE][draws].mean(axis=1) / scores[name][draws].mean(axis=1)
        result["methods"][name]["msis_cut_by_ensemble"] = float(1 - scores[ENSEMBLE].mean() / scores[name].mean())
        result["methods"][name]["msis_cut_95ci"] = [float(v) for v in np.percentile(change, [2.5, 97.5])]
    (out / "intervals.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
