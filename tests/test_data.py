"""Panel reproducibility, censoring, and chronological-label checks."""

from __future__ import annotations

import pandas as pd

from data.generate_data import (
    FEATURE_COLUMNS,
    censored_mask,
    generate_customer_months,
    validate_no_post_exit,
)


def test_generation_is_reproducible():
    first = generate_customer_months(seed=42, n_customers=250)
    second = generate_customer_months(seed=42, n_customers=250)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_histories_not_schema():
    first = generate_customer_months(seed=42, n_customers=250)
    second = generate_customer_months(seed=43, n_customers=250)
    assert first.columns.equals(second.columns)
    assert not first[FEATURE_COLUMNS].equals(second[FEATURE_COLUMNS])


def test_schema_ranges_and_unique_customer_month(monthly):
    assert not monthly.duplicated(["customer_id", "month_index"]).any()
    assert monthly["month_index"].between(1, 18).all()
    assert monthly["cohort_index"].between(1, 8).all()
    assert monthly["tenure_months"].ge(1).all()
    assert monthly["account_balance"].ge(0).all()
    assert monthly["monthly_usage_hours"].gt(0).all()
    assert monthly["active_days_30"].between(1, 30).all()
    assert monthly["complaints_90d"].between(0, 12).all()
    assert set(monthly["churn_during_month"].unique()) == {0, 1}


def test_no_records_occur_after_exit(monthly):
    validate_no_post_exit(monthly)
    exits = monthly.loc[monthly["churn_during_month"] == 1, "customer_id"]
    assert exits.is_unique
    last_month = monthly.groupby("customer_id")["month_index"].max()
    for customer in exits:
        exit_month = monthly.loc[
            (monthly["customer_id"] == customer) & (monthly["churn_during_month"] == 1),
            "month_index",
        ].iloc[0]
        assert last_month.loc[customer] == exit_month


def test_each_feature_month_strictly_predates_label(labeled):
    assert labeled["month_index"].lt(labeled["label_month_index"]).all()
    assert (labeled["label_month_index"] == labeled["month_index"] + 1).all()
    assert labeled["churn_during_month"].eq(0).all()
    assert labeled["month_index"].max() == 17


def test_censored_and_exit_rows_are_not_labeled(monthly, labeled):
    assert int(censored_mask(monthly).sum()) > 0
    eligible_pairs = set(zip(labeled["customer_id"], labeled["month_index"], strict=True))
    censored = monthly.loc[censored_mask(monthly)]
    assert not any(
        (customer, month) in eligible_pairs
        for customer, month in zip(censored["customer_id"], censored["month_index"], strict=True)
    )


def test_chronological_split_boundaries(labeled):
    expected = {
        "train": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        "validation": {12, 13, 14},
        "test": {15, 16, 17},
    }
    for split, months in expected.items():
        assert set(labeled.loc[labeled["split"] == split, "month_index"]) == months


def test_simulator_truth_is_not_a_predictor(monthly):
    forbidden = [column for column in monthly if "probability" in column or "frailty" in column]
    assert forbidden == []
    assert "churn_next_month" not in FEATURE_COLUMNS
