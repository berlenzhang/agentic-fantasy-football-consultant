"""sim.calibration: the reliability curve and Brier score, against synthetic predictions whose
true calibration is known by construction."""

import numpy as np
import pytest

from ffa.sim.calibration import calibration_curve


def test_perfectly_calibrated_predictions_match_observed_rate_in_every_populated_bin() -> None:
    rng = np.random.default_rng(0)
    # For each of several probabilities, generate many outcomes with exactly that win rate —
    # "perfectly calibrated" by construction, since the outcome-generating probability IS the
    # prediction.
    probabilities = [0.1, 0.3, 0.5, 0.7, 0.9]
    predicted = []
    won = []
    for p in probabilities:
        draws = rng.random(5000) < p
        predicted.extend([p] * 5000)
        won.extend(draws.tolist())

    result = calibration_curve(predicted, won, n_bins=10)
    zipped = zip(result.predicted_mean, result.observed_rate, result.bin_count, strict=True)
    for mean, rate, count in zipped:
        if count == 0:
            continue
        assert mean is not None and rate is not None
        assert rate == pytest.approx(mean, abs=0.03)
    # Brier score is NOT itself a calibration check: even a perfectly-calibrated predictor of
    # genuinely uncertain events has a Brier score bounded below by E[p(1-p)] (its outcomes'
    # own irreducible variance), which for these five probabilities is ~0.17, not 0 — the
    # reliability-curve match above is the real calibration check for this test.
    expected_floor = sum(p * (1 - p) for p in probabilities) / len(probabilities)
    assert result.brier_score == pytest.approx(expected_floor, abs=0.01)


def test_a_badly_calibrated_predictor_gets_a_worse_brier_score() -> None:
    rng = np.random.default_rng(1)
    n = 5000
    # Overconfident: always says 95%, but is only actually right half the time.
    predicted = [0.95] * n
    won = (rng.random(n) < 0.5).tolist()
    result = calibration_curve(predicted, won, n_bins=10)
    assert result.brier_score > 0.35  # (0.95 - 0)^2 half the time, (0.95-1)^2 the other half
    assert result.observed_rate[-1] == pytest.approx(0.5, abs=0.03)
    assert result.predicted_mean[-1] == pytest.approx(0.95, abs=1e-9)


def test_a_constant_50_percent_predictor_against_true_coin_flips_scores_about_point_25() -> None:
    rng = np.random.default_rng(2)
    n = 20_000
    predicted = [0.5] * n
    won = (rng.random(n) < 0.5).tolist()
    result = calibration_curve(predicted, won, n_bins=10)
    assert result.brier_score == pytest.approx(0.25, abs=0.01)


def test_bin_counts_sum_to_the_total_number_of_predictions() -> None:
    predicted = [0.05, 0.15, 0.55, 0.95, 0.5]
    won = [False, True, True, True, False]
    result = calibration_curve(predicted, won, n_bins=10)
    assert sum(result.bin_count) == len(predicted)
    assert len(result.bin_edges) == 11
    assert result.bin_edges[0] == 0.0 and result.bin_edges[-1] == 1.0


def test_a_prediction_of_exactly_1_lands_in_the_last_bin() -> None:
    result = calibration_curve([1.0], [True], n_bins=10)
    assert result.bin_count[-1] == 1
    assert result.bin_count[:-1] == (0,) * 9


def test_empty_bins_report_none_rather_than_a_fabricated_rate() -> None:
    result = calibration_curve([0.05], [True], n_bins=10)
    assert result.bin_count[0] == 1
    assert all(c == 0 for c in result.bin_count[1:])
    assert result.predicted_mean[1] is None
    assert result.observed_rate[1] is None


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        calibration_curve([0.5, 0.5], [True])


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calibration_curve([], [])


def test_out_of_range_predictions_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibration_curve([1.5], [True])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibration_curve([-0.1], [False])
