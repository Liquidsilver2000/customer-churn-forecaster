"""Independent outreach metrics, gains, baselines, and failure cases."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import (
    gains_curve,
    model_comparison,
    monthly_outreach_metrics,
    outreach_metrics,
    probability_metrics,
    stress_shift_check,
)
from src.model import score_drivers


def test_outreach_metrics_match_independent_top_k_calculation():
    truth = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    scores = np.array([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
    metrics = outreach_metrics(truth, scores, 0.20)
    assert metrics["outreach_seats"] == 2
    assert metrics["selected_churners"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.25
    assert metrics["eligible_churn_rate"] == 0.4
    assert metrics["lift"] == 1.25
    assert metrics["below_cutoff_churners"] == 3


def test_no_positive_month_returns_na_recall_and_lift():
    metrics = outreach_metrics([0, 0, 0, 0], [0.9, 0.8, 0.2, 0.1], 0.25)
    assert metrics["selected_churners"] == 0
    assert metrics["precision"] == 0
    assert np.isnan(metrics["recall"])
    assert np.isnan(metrics["lift"])


def test_lift_uses_eligible_cohort_rate_not_external_rate():
    truth = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    scores = np.linspace(1, 0, 10)
    metrics = outreach_metrics(truth, scores, 0.10)
    assert metrics["eligible_churn_rate"] == 0.10
    assert metrics["precision"] == 1.0
    assert metrics["lift"] == 10.0


def test_gains_curve_has_random_reference_and_correct_final_recall():
    curve = gains_curve([0, 1, 0, 1], {"model": [0.9, 0.8, 0.2, 0.1]})
    assert curve.iloc[0]["cumulative_recall"] == 0
    assert curve.iloc[-1]["cumulative_recall"] == 1
    assert curve.iloc[1]["cumulative_recall"] == 0
    assert np.allclose(curve["random_recall"], curve["population_fraction"])


def test_no_positive_gains_curve_is_na_not_infinite():
    curve = gains_curve([0, 0], {"model": [0.8, 0.2]})
    assert curve["cumulative_recall"].isna().all()


def test_brier_matches_independent_calculation(final_scored):
    truth = final_scored["churn_next_month"].to_numpy()
    scores = final_scored["logistic_probability"].to_numpy()
    metrics = probability_metrics(truth, scores)
    assert np.isclose(metrics["brier"], np.mean((scores - truth) ** 2))


def test_baseline_uses_training_rate_and_identical_records(labeled, artifacts):
    comparison = model_comparison(artifacts.predictions, "test")
    baseline = comparison.loc[comparison["model"] == "Eligibility-rate baseline"].iloc[0]
    train_rate = labeled.loc[labeled["split"] == "train", "churn_next_month"].mean()
    assert baseline["count"] == (labeled["split"] == "test").sum()
    assert np.isclose(
        baseline["eligible_churn_rate"], labeled.loc[labeled["split"] == "test", "churn_next_month"].mean()
    )
    assert baseline["roc_auc"] == 0.5
    assert np.isclose(artifacts.train_churn_rate, train_rate)


def test_score_drivers_reconstruct_logistic_probability(final_scored, artifacts):
    drivers, intercept, probability = score_drivers(final_scored.iloc[0], artifacts)
    assert np.isclose(probability, final_scored.iloc[0]["logistic_probability"], atol=1e-12)
    log_odds = np.log(probability / (1 - probability))
    assert np.isclose(intercept + drivers["contribution"].sum(), log_odds, atol=1e-12)


def test_more_capacity_never_finds_fewer_churners_on_fixed_scores(final_scored):
    recalls = [
        outreach_metrics(final_scored["churn_next_month"], final_scored["logistic_probability"], capacity)[
            "recall"
        ]
        for capacity in np.linspace(0.01, 1, 100)
    ]
    assert all(higher >= lower for lower, higher in zip(recalls, recalls[1:], strict=False))


def test_month_with_no_positives_survives_monthly_evaluation():
    frame = pd.DataFrame(
        {
            "month_index": [15, 15, 16, 16],
            "observed_month": ["2025-03"] * 2 + ["2025-04"] * 2,
            "churn_next_month": [0, 0, 1, 0],
            "score": [0.8, 0.2, 0.7, 0.1],
        }
    )
    result = monthly_outreach_metrics(frame, "score", 0.5)
    assert np.isnan(result.iloc[0]["recall"])
    assert np.isnan(result.iloc[0]["lift"])
    assert result.iloc[1]["recall"] == 1


def test_stress_shift_exposes_outreach_failure(final_scored):
    comparison, stressed = stress_shift_check(
        final_scored["churn_next_month"], final_scored["logistic_probability"], seed=42
    )
    assert len(stressed) == len(final_scored)
    assert comparison.iloc[1]["brier"] > comparison.iloc[0]["brier"]
    assert comparison.iloc[1]["recall"] < comparison.iloc[0]["recall"]
