"""95% prediction intervals and the official M4 interval score."""

import numpy as np

from deepforecast.metrics import mase_scale


LEVEL = 0.95


def scales(histories: list[np.ndarray], season: int) -> np.ndarray:
    return np.array([mase_scale(h, season) for h in histories])


def conformal_width(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray, level: float = LEVEL) -> np.ndarray:
    """Half width per forecast step, in units of a series' scale, from forecasts of held-out values.

    For each step it is the ``level`` quantile, over series, of the scaled absolute error, with the
    finite-sample correction of split conformal prediction. A series that never moved before the
    held-out values has no scale and is left out."""
    moved = scale > 0
    errors = np.sort(np.abs(actual - forecast)[moved] / scale[moved, None], axis=0)
    rank = int(np.ceil((len(errors) + 1) * level))
    if rank > len(errors):
        raise ValueError("Too few series for this level")
    return errors[rank - 1]


def around(forecast: np.ndarray, width: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval around a point forecast. M4 series are positive, so the lower limit stops at zero."""
    half = width * scale[:, None]
    return np.maximum(forecast - half, 0.0), forecast + half


def naive_interval(histories: list[np.ndarray], horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """The interval benchmark of the M4 competition: Naive, with errors of a random walk."""
    last = np.array([h[-1] for h in histories])[:, None]
    sigma = np.array([np.sqrt(np.mean(np.diff(h) ** 2)) for h in histories])[:, None]
    half = 1.959964 * sigma * np.sqrt(np.arange(1, horizon + 1))
    return last - half, last + half


def msis(actual: np.ndarray, low: np.ndarray, high: np.ndarray, scale: np.ndarray, level: float = LEVEL) -> np.ndarray:
    """Mean scaled interval score per series: the width, plus a penalty for each value outside. Lower is better."""
    penalty = 2 / (1 - level)
    score = (high - low) + penalty * np.maximum(low - actual, 0) + penalty * np.maximum(actual - high, 0)
    return score.mean(axis=1) / scale


def coverage(actual: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Share of the horizon inside the interval, per series."""
    return ((actual >= low) & (actual <= high)).mean(axis=1)
