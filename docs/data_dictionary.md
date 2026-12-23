# Data dictionary

All customers and activity are fictional. Dates begin at 2024-01 only to provide a reproducible calendar; they do not represent real accounts.

| Field | Type / units | Description | Model role |
|---|---|---|---|
| `customer_id` | string | Unique synthetic customer, `CUST-00001` onward | Identifier and stable rank tie-breaker |
| `cohort_index` | integer, 1–8 | Simulated acquisition month number | Cohort grouping |
| `cohort_month` | YYYY-MM | Acquisition cohort calendar label | Cohort grouping |
| `month_index` | integer, 1–18 | Observed feature month | Chronological ordering |
| `observed_month` | YYYY-MM | Feature-month calendar label | Reporting |
| `account_balance` | USD, nonnegative | Simulated balance at the observed month | Numeric predictor |
| `monthly_usage_hours` | hours, positive | Product usage during the observed month | Numeric predictor |
| `active_days_30` | integer days, 1–30 | Active days in the recent 30-day window | Numeric predictor |
| `complaints_90d` | integer count, 0–12 | Complaints in the recent 90-day window | Numeric predictor |
| `service_incidents_90d` | integer count, ≥0 | Service incidents in the recent 90-day window | Numeric predictor |
| `tenure_months` | integer months, ≥1 | Months since simulated acquisition, including current | Numeric predictor |
| `usage_change_1m` | ratio | Usage divided by prior-month usage minus 1; first month is 0 | Numeric predictor |
| `balance_change_1m` | ratio | Balance change divided by prior balance; first month is 0 | Numeric predictor |
| `churn_during_month` | binary, 0/1 | Exit at the end of the current raw monthly record | Label construction |
| `churn_next_month` | binary, 0/1 | Attrition at t+1 for an eligible customer active after t | Target |
| `label_month_index` | integer, 2–18 | `month_index + 1` | Leakage check |
| `label_month` | YYYY-MM | Outcome-month calendar label | Reporting |
| `split` | category | Train, validation, or test based on feature month | Partition |
| `logistic_probability` | probability, 0–1 | Fixed logistic estimate of next-month churn | Ranking candidate |
| `tree_probability` | probability, 0–1 | Fixed tree-ensemble estimate | Ranking candidate |
| `baseline_probability` | probability, 0–1 | Training churn rate assigned to every row | Naive reference |
| `predicted_churn_risk` | probability, 0–1 | Currently selected model's score | Outreach ranking |
| `outreach_rank` | integer, 1–N | Descending-risk rank within the selected eligible cohort | Decision output |
| `selected_for_outreach` | Boolean | Rank is within ceiling(capacity × eligible rows) | Decision output |

## Generation assumptions

- Acquisition occurs uniformly across months 1–8. Baseline usage and balance follow lognormal distributions.
- Usage has a sinusoidal seasonal component, customer-specific trend, and lognormal monthly noise. Active days saturate as usage grows.
- Incidents follow a customer-specific Poisson rate; complaints depend partly on incidents. Balances follow a noisy monthly change with an incident-related reduction.
- Churn log-odds combine incidents, complaints, engagement, tenure, usage and balance changes, early-tenure effects, and unobserved Gaussian customer frailty. Simulator truth is not included among predictors.
- Exit is a conditional Bernoulli draw each month. No rows occur after exit.

## Missingness, noise, and edge cases

The default generator creates **no missing values**. The model preprocessor replaces unexpected numeric missing or infinite values with training medians and uses unit scale for constant training features.

Customers active at month 18 are censored and excluded from supervised labels. Exit-month rows are excluded because the customer is no longer active after that month. Empty selections produce helpful messages. No-positive months return N/A for recall and lift; empty exports preserve their headers. Invalid seeds, customer counts, capacities, and inputs raise explicit errors.
