"""Ranking, reset, filters, and reproducible export checks."""

from __future__ import annotations

import io
import json
import math

import pandas as pd

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    rank_outreach,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def ranked(final_scored):
    frame = final_scored.copy()
    frame["predicted_churn_risk"] = frame["logistic_probability"]
    return rank_outreach(frame, "logistic_probability", 0.15)


def test_reset_restores_fresh_defaults():
    first = reset_settings()
    first["capacity"] = 0.30
    second = reset_settings()
    assert second == DEFAULT_SETTINGS
    assert second["seed"] == 42
    assert second["n_customers"] == 2_000
    assert second["capacity"] == 0.05


def test_comparison_states_changed_settings():
    current = {**reset_settings(), "capacity": 0.15, "n_customers": 4_000}
    changes = settings_changes(current)
    assert any("5% → 15%" in change for change in changes)
    assert any("2,000 customers → 4,000 customers" in change for change in changes)
    assert settings_changes(reset_settings()) == []


def test_ranking_is_stable_and_uses_ceiling_capacity(final_scored):
    result = ranked(final_scored)
    assert result["outreach_rank"].tolist() == list(range(1, len(result) + 1))
    assert result["selected_for_outreach"].sum() == math.ceil(len(result) * 0.15)
    assert result["logistic_probability"].is_monotonic_decreasing


def test_filters_preserve_scores_and_partition(final_scored):
    result = ranked(final_scored)
    selected = filter_results(result, "Selected for outreach")
    below = filter_results(result, "Below outreach cutoff")
    churners = filter_results(result, "Observed churners")
    assert selected["selected_for_outreach"].all()
    assert not below["selected_for_outreach"].any()
    assert churners["churn_next_month"].eq(1).all()
    assert len(selected) + len(below) == len(result)


def test_csv_export_round_trip_has_exact_filtered_rows(final_scored):
    result = ranked(final_scored)
    selected = filter_results(result, "Selected for outreach")
    restored = pd.read_csv(io.BytesIO(results_to_csv(selected)))
    assert len(restored) == len(selected)
    assert restored["customer_id"].tolist() == selected["customer_id"].tolist()
    assert restored["selected_for_outreach"].all()


def test_empty_export_keeps_header(final_scored):
    empty = ranked(final_scored).iloc[0:0]
    restored = pd.read_csv(io.BytesIO(results_to_csv(empty)))
    assert restored.empty
    assert "customer_id" in restored.columns


def test_json_export_contains_chronological_reproduction_controls():
    payload = json.loads(settings_to_json(reset_settings()))
    assert payload["settings"]["seed"] == 42
    assert payload["settings"]["n_customers"] == 2_000
    assert payload["chronological_split"]["test_months"] == "15–17"
    assert "month t+1" in payload["label"]
