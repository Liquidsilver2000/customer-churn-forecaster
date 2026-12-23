"""Chronological probability, outreach, gains, and stress calculations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def probability_metrics(
    y_true: pd.Series | np.ndarray, probability: pd.Series | np.ndarray
) -> dict[str, float | int]:
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if len(truth) == 0 or len(truth) != len(scores):
        raise ValueError("y_true and probability must be non-empty and equally sized")
    positives = int(truth.sum())
    has_both_classes = 0 < positives < len(truth)
    return {
        "count": int(len(truth)),
        "positives": positives,
        "eligible_churn_rate": float(truth.mean()),
        "brier": float(brier_score_loss(truth, scores)),
        "roc_auc": float(roc_auc_score(truth, scores)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(truth, scores)) if positives else float("nan"),
    }


def outreach_metrics(
    y_true: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
    capacity: float,
) -> dict[str, float | int]:
    """Evaluate top-k outreach using only the eligible cohort's positive rate."""
    if not 0 < capacity <= 1:
        raise ValueError("capacity must be greater than 0 and at most 1")
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if len(truth) == 0 or len(truth) != len(scores):
        raise ValueError("y_true and probability must be non-empty and equally sized")
    seats = math.ceil(len(truth) * capacity)
    order = np.argsort(-scores, kind="stable")
    selected = order[:seats]
    selected_churners = int(truth[selected].sum())
    total_churners = int(truth.sum())
    cohort_rate = float(truth.mean())
    precision = float(selected_churners / seats)
    recall = float(selected_churners / total_churners) if total_churners else float("nan")
    lift = float(precision / cohort_rate) if total_churners else float("nan")
    return {
        "capacity": float(capacity),
        "eligible_count": int(len(truth)),
        "outreach_seats": int(seats),
        "selected_churners": selected_churners,
        "total_churners": total_churners,
        "below_cutoff_churners": int(total_churners - selected_churners),
        "eligible_churn_rate": cohort_rate,
        "precision": precision,
        "recall": recall,
        "lift": lift,
    }


def gains_curve(
    y_true: pd.Series | np.ndarray,
    probabilities: dict[str, pd.Series | np.ndarray],
) -> pd.DataFrame:
    """Compute cumulative gains and a random-selection reference for each model."""
    truth = np.asarray(y_true, dtype=int)
    total_positives = int(truth.sum())
    frames: list[pd.DataFrame] = []
    for model_name, values in probabilities.items():
        scores = np.asarray(values, dtype=float)
        order = np.argsort(-scores, kind="stable")
        sorted_truth = truth[order]
        cumulative = np.concatenate(([0], np.cumsum(sorted_truth)))
        fraction = np.arange(len(truth) + 1) / len(truth)
        recall = cumulative / total_positives if total_positives else np.full(len(truth) + 1, np.nan)
        frames.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "population_fraction": fraction,
                    "customers_contacted": np.arange(len(truth) + 1),
                    "cumulative_churners": np.concatenate(([0], np.cumsum(sorted_truth))),
                    "cumulative_recall": recall,
                    "random_recall": fraction,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def model_comparison(predictions: dict[str, pd.DataFrame], split: str) -> pd.DataFrame:
    partition = predictions[split]
    truth = partition["churn_next_month"]
    rows = []
    for model_name, column in (
        ("Logistic regression", "logistic_probability"),
        ("Tree ensemble", "tree_probability"),
        ("Eligibility-rate baseline", "baseline_probability"),
    ):
        rows.append(
            {
                "model": model_name,
                "split": split,
                **probability_metrics(truth, partition[column]),
            }
        )
    return pd.DataFrame(rows)


def cohort_heatmap_table(labeled: pd.DataFrame) -> pd.DataFrame:
    """Summarize next-month churn by acquisition cohort and observed month."""
    return (
        labeled.groupby(["cohort_index", "cohort_month", "month_index", "observed_month"], observed=True)
        .agg(
            eligible=("customer_id", "size"),
            churners=("churn_next_month", "sum"),
            churn_rate=("churn_next_month", "mean"),
        )
        .reset_index()
    )


def monthly_outreach_metrics(
    scored_test: pd.DataFrame, probability_column: str, capacity: float = 0.15
) -> pd.DataFrame:
    """Evaluate each month independently, preserving no-positive N/A semantics."""
    rows = []
    for _month, group in scored_test.groupby("month_index", sort=True):
        rows.append(
            {
                "observed_month": group["observed_month"].iloc[0],
                **outreach_metrics(group["churn_next_month"], group[probability_column], capacity),
            }
        )
    return pd.DataFrame(rows)


def stress_shift_check(
    y_true: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
    capacity: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Illustrate failure when new churn concentrates below the model cutoff."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    rng = np.random.default_rng(seed + 8_173)
    stressed = truth.copy()
    eligible = truth == 0
    added_risk = 0.025 + 0.15 * (1 - scores)
    stressed[eligible] = rng.binomial(1, added_risk[eligible])
    rows = []
    for scenario, outcomes in (("Observed final month", truth), ("Fictional low-score surge", stressed)):
        rows.append(
            {
                "scenario": scenario,
                **outreach_metrics(outcomes, scores, capacity),
                "brier": probability_metrics(outcomes, scores)["brier"],
            }
        )
    return pd.DataFrame(rows), stressed
