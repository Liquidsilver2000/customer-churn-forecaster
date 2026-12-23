"""Synthetic customer-month generation and next-month label construction."""

from .generate_data import (
    FEATURE_COLUMNS,
    build_modeling_table,
    censored_mask,
    generate_customer_months,
)

__all__ = [
    "FEATURE_COLUMNS",
    "build_modeling_table",
    "censored_mask",
    "generate_customer_months",
]
