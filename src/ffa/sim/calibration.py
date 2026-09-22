"""Checking whether simulate_matchup's win probabilities are calibrated, for backtesting.

A well-calibrated 70% win probability should, across many predictions, come true about 70% of
the time. Nothing here checks that on its own — it only becomes checkable once real completed
weeks produce (predicted probability, did I actually win) pairs, which is what backtesting
against real historical matchups produces. This module turns those pairs into the two standard
checks: a reliability curve (predicted vs. observed rate, bucketed) and the Brier score (mean
squared error between each prediction and its 0/1 outcome — 0 is perfect, and a population where
every game is a true coin flip gives a constant "always predict 50%" a Brier score of 0.25).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    bin_edges: tuple[float, ...]  # n_bins + 1 edges spanning [0, 1]
    bin_count: tuple[int, ...]
    predicted_mean: tuple[float | None, ...]  # None for a bin with no predictions in it
    observed_rate: tuple[float | None, ...]
    brier_score: float


def calibration_curve(
    predicted_win_probability: Sequence[float],
    won: Sequence[bool],
    *,
    n_bins: int = 10,
) -> CalibrationResult:
    """Bucket ``predicted_win_probability`` into ``n_bins`` equal-width bins over ``[0, 1]`` and
    compare each bin's mean prediction against its actual win rate, alongside the overall Brier
    score. Perfect calibration is every bin's ``observed_rate`` matching its ``predicted_mean``.
    """
    if len(predicted_win_probability) != len(won):
        raise ValueError("predicted_win_probability and won must be the same length")
    if not predicted_win_probability:
        raise ValueError("need at least one prediction")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")

    predicted = np.asarray(predicted_win_probability, dtype=np.float64)
    outcomes = np.asarray(won, dtype=np.float64)
    if np.any((predicted < 0.0) | (predicted > 1.0)):
        raise ValueError("predicted_win_probability must fall within [0, 1]")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bins are [edge_i, edge_i+1), except the last, which also takes a prediction of exactly 1.0.
    bin_index = np.clip(np.digitize(predicted, edges[1:-1], right=False), 0, n_bins - 1)

    bin_count: list[int] = []
    predicted_mean: list[float | None] = []
    observed_rate: list[float | None] = []
    for b in range(n_bins):
        mask = bin_index == b
        count = int(mask.sum())
        bin_count.append(count)
        predicted_mean.append(float(predicted[mask].mean()) if count else None)
        observed_rate.append(float(outcomes[mask].mean()) if count else None)

    return CalibrationResult(
        bin_edges=tuple(float(e) for e in edges),
        bin_count=tuple(bin_count),
        predicted_mean=tuple(predicted_mean),
        observed_rate=tuple(observed_rate),
        brier_score=float(np.mean((predicted - outcomes) ** 2)),
    )
