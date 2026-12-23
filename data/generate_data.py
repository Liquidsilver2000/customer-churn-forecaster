"""Generate fictional monthly customer activity and next-month churn labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "account_balance",
    "monthly_usage_hours",
    "active_days_30",
    "complaints_90d",
    "service_incidents_90d",
    "tenure_months",
    "usage_change_1m",
    "balance_change_1m",
]
START_PERIOD = pd.Period("2024-01", freq="M")


def month_label(month_index: int) -> str:
    """Convert a one-based simulated month to its fictional calendar label."""
    return str(START_PERIOD + (month_index - 1))


def generate_customer_months(seed: int = 42, n_customers: int = 2_000) -> pd.DataFrame:
    """Simulate up to 18 monthly records per customer, stopping after exit.

    Features describe activity during the observed month. `churn_during_month`
    marks an exit at the end of that month. No row occurs after that exit.
    """
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if not 200 <= n_customers <= 50_000:
        raise ValueError("n_customers must be between 200 and 50,000")

    rng = np.random.default_rng(seed)
    records: list[dict[str, float | int | str]] = []
    for customer_number in range(1, n_customers + 1):
        customer_id = f"CUST-{customer_number:05d}"
        cohort_index = int(rng.integers(1, 9))
        base_usage = float(rng.lognormal(np.log(22), 0.35))
        previous_usage = base_usage
        previous_balance = float(rng.lognormal(np.log(3_200), 0.60))
        household_frailty = float(rng.normal(0, 0.25))
        incident_rate = float(rng.uniform(0.08, 0.65))
        usage_trend = float(rng.uniform(-0.012, 0.008))

        for month_index in range(cohort_index, 19):
            tenure = month_index - cohort_index + 1
            seasonal = 1 + 0.08 * np.sin((month_index - 1) / 2.5)
            usage = max(
                0.1,
                base_usage * seasonal * (1 + usage_trend * tenure) * float(rng.lognormal(0, 0.16)),
            )
            incidents = int(rng.poisson(incident_rate))
            complaints = int(min(12, rng.poisson(0.05 + 0.48 * incidents)))
            active_days = int(np.clip(round(30 * (1 - np.exp(-usage / 18)) + rng.normal(0, 1.8)), 1, 30))
            balance = max(
                0.0,
                previous_balance + rng.normal(45, 190) - 32 * incidents,
            )
            usage_change = usage / previous_usage - 1
            balance_change = (balance - previous_balance) / max(previous_balance, 1)
            churn_log_odds = (
                -4.70
                + 1.35 * incidents
                + 1.20 * complaints
                - 0.18 * (active_days - 20)
                - 0.024 * tenure
                - 1.50 * usage_change
                - 3.5 * min(balance_change, 0)
                + (0.20 if tenure < 4 else 0.0)
                + household_frailty
            )
            churn_probability = 1 / (1 + np.exp(-churn_log_odds))
            churn = int(rng.binomial(1, churn_probability))
            records.append(
                {
                    "customer_id": customer_id,
                    "cohort_index": cohort_index,
                    "cohort_month": month_label(cohort_index),
                    "month_index": month_index,
                    "observed_month": month_label(month_index),
                    "tenure_months": tenure,
                    "account_balance": round(balance, 2),
                    "monthly_usage_hours": round(usage, 3),
                    "active_days_30": active_days,
                    "complaints_90d": complaints,
                    "service_incidents_90d": incidents,
                    "usage_change_1m": round(usage_change, 6),
                    "balance_change_1m": round(balance_change, 6),
                    "churn_during_month": churn,
                }
            )
            if churn:
                break
            previous_usage = usage
            previous_balance = balance

    columns = [
        "customer_id",
        "cohort_index",
        "cohort_month",
        "month_index",
        "observed_month",
        *FEATURE_COLUMNS,
        "churn_during_month",
    ]
    monthly = pd.DataFrame(records, columns=columns)
    validate_no_post_exit(monthly)
    return monthly


def validate_no_post_exit(monthly: pd.DataFrame) -> None:
    """Raise if a customer has multiple exits or activity after an exit."""
    ordered = monthly.sort_values(["customer_id", "month_index"])
    for _, group in ordered.groupby("customer_id", sort=False):
        exits = group.index[group["churn_during_month"] == 1].tolist()
        if len(exits) > 1:
            raise ValueError("customer has more than one exit")
        if exits and exits[0] != group.index[-1]:
            raise ValueError("customer has records after exit")


def censored_mask(monthly: pd.DataFrame) -> pd.Series:
    """Identify active customers whose next-month outcome is unobserved."""
    ordered = monthly.sort_values(["customer_id", "month_index"])
    next_churn = ordered.groupby("customer_id")["churn_during_month"].shift(-1)
    mask = (ordered["churn_during_month"] == 0) & next_churn.isna()
    return mask.reindex(monthly.index, fill_value=False)


def build_modeling_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Keep active rows with an observed t+1 label and chronological splits.

    Exit-month rows and active rows without a next-month observation are not
    eligible. Every retained feature month is strictly before its label month.
    """
    validate_no_post_exit(monthly)
    ordered = monthly.sort_values(["customer_id", "month_index"]).copy()
    grouped = ordered.groupby("customer_id", sort=False)
    next_churn = grouped["churn_during_month"].shift(-1)
    next_month = grouped["month_index"].shift(-1)
    eligible = (
        (ordered["churn_during_month"] == 0) & next_churn.notna() & next_month.eq(ordered["month_index"] + 1)
    )
    labeled = ordered.loc[eligible].copy()
    labeled["churn_next_month"] = next_churn.loc[eligible].astype(int)
    labeled["label_month_index"] = labeled["month_index"] + 1
    labeled["label_month"] = labeled["label_month_index"].map(month_label)
    labeled["split"] = pd.cut(
        labeled["month_index"],
        bins=[0, 11, 14, 17],
        labels=["train", "validation", "test"],
    ).astype(str)
    if not labeled["month_index"].lt(labeled["label_month_index"]).all():
        raise AssertionError("Every feature must predate its label")
    if labeled.empty:
        raise ValueError("No eligible labeled customer-months")
    return labeled.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int, default=2_000)
    parser.add_argument("--output", type=Path, default=Path("data/customer_months.csv"))
    args = parser.parse_args()
    monthly = generate_customer_months(args.seed, args.customers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(args.output, index=False)
    labeled = build_modeling_table(monthly)
    print(f"Wrote {len(monthly):,} monthly records to {args.output}; {len(labeled):,} eligible labeled rows")


if __name__ == "__main__":
    main()
