"""Settings, filtering, and export helpers independent of Streamlit."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_customers": 2_000,
    "model": "Logistic regression",
    "capacity": 0.05,
    "workflow": "1 · Inputs",
    "result_filter": "All eligible customers",
    "selected_id": None,
    "selected_cohort": "2024-01",
    "selected_month": 17,
}
MODEL_COLUMNS = {
    "Logistic regression": "logistic_probability",
    "Tree ensemble": "tree_probability",
    "Eligibility-rate baseline": "baseline_probability",
}


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {
        "seed": "random seed",
        "n_customers": "customer count",
        "model": "model",
        "capacity": "outreach capacity",
    }
    changes: list[str] = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "capacity":
                before = f"{float(before):.0%}"
                after = f"{float(after):.0%}"
            elif key == "n_customers":
                before = f"{int(before):,} customers"
                after = f"{int(after):,} customers"
            changes.append(f"{label}: {before} → {after}")
    return changes


def rank_outreach(results: pd.DataFrame, probability_column: str, capacity: float) -> pd.DataFrame:
    """Assign stable ranks and outreach flags without changing fixed scores."""
    if not 0 < capacity <= 1:
        raise ValueError("capacity must be greater than 0 and at most 1")
    ranked = results.sort_values([probability_column, "customer_id"], ascending=[False, True]).copy()
    ranked["outreach_rank"] = range(1, len(ranked) + 1)
    seats = math.ceil(len(ranked) * capacity) if len(ranked) else 0
    ranked["selected_for_outreach"] = ranked["outreach_rank"] <= seats
    return ranked


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All eligible customers":
        return results.copy()
    if filter_name == "Selected for outreach":
        return results.loc[results["selected_for_outreach"]].copy()
    if filter_name == "Below outreach cutoff":
        return results.loc[~results["selected_for_outreach"]].copy()
    if filter_name == "Observed churners":
        return results.loc[results["churn_next_month"] == 1].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "customer_id",
        "cohort_month",
        "observed_month",
        "label_month",
        "split",
        "account_balance",
        "monthly_usage_hours",
        "active_days_30",
        "complaints_90d",
        "service_incidents_90d",
        "tenure_months",
        "usage_change_1m",
        "balance_change_1m",
        "churn_next_month",
        "predicted_churn_risk",
        "outreach_rank",
        "selected_for_outreach",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Customer Churn Forecaster",
        "data_kind": "fictional synthetic customer-month records",
        "settings": settings,
        "chronological_split": {
            "train_months": "1–11",
            "validation_months": "12–14",
            "test_months": "15–17",
        },
        "label": "churn in month t+1 among customers active after month t",
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
