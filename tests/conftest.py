"""Shared deterministic fixtures for the churn correctness suite."""

from __future__ import annotations

import pytest

from data.generate_data import build_modeling_table, generate_customer_months
from src.model import combine_predictions, train_models


@pytest.fixture(scope="session")
def monthly():
    return generate_customer_months(seed=42, n_customers=400)


@pytest.fixture(scope="session")
def labeled(monthly):
    return build_modeling_table(monthly)


@pytest.fixture(scope="session")
def artifacts(labeled):
    return train_models(labeled, seed=42)


@pytest.fixture(scope="session")
def scored(labeled, artifacts):
    return combine_predictions(labeled, artifacts)


@pytest.fixture(scope="session")
def final_scored(scored):
    return scored.loc[scored["month_index"] == scored["month_index"].max()].copy()
