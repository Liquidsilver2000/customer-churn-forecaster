# Methodology

## Question and scope

The project asks: **which fictional customers should a retention team contact first, and how many observed churners remain below a fixed outreach cutoff?** It is an educational simulation, not a deployed retention system. Precision, recall, and lift describe ranking quality only; they never estimate prevented churn or retained revenue.

## Synthetic customer-month population

`data/generate_data.py` simulates 2,000 customers by default over 18 months. Each customer enters during months 1–8 and has a baseline usage level, balance, incident rate, gradual usage trend, and unobserved frailty. Monthly activity includes service incidents, complaints, usage, active days, balance changes, and tenure.

A latent logistic equation combines current behavior with customer frailty. A Bernoulli draw determines exit at the end of the current month. Histories stop immediately after that exit. The latent probability and frailty are not exported as predictors. The default generator has no missing values; preprocessing supports unexpected numeric missingness using training medians.

## Eligible labels and censoring

For a customer-month at time \(t\), the target is churn during \(t+1\). A row is eligible only if:

1. the customer does not exit during month \(t\);
2. a record exists at \(t+1\); and
3. the next record is exactly one month later.

Exit-month rows and active rows without an observed next month are excluded. Every retained feature month is strictly before its label month. Month 18 therefore supplies outcomes for month 17 but has no label of its own. The final guided month is month 17 (2025-05).

## Chronological partitions

| Partition | Feature months | Purpose |
|---|---|---|
| Train | 1–11 | Preprocessing and model fitting |
| Validation | 12–14 | Development-time comparison |
| Test | 15–17 | Reserved evaluation and guided scenarios |

No random row split is used. Repeated customers across months are expected; the split prevents future months from training the model, not dependence between repeated customer histories. Median imputation, centering, and scaling are fit on training months only and frozen thereafter.

## Models and baseline

- **Logistic regression:** standardized numeric features, additive on the churn log-odds scale. The Analysis view exposes each scaled feature × coefficient contribution.
- **Histogram gradient boosting:** 160 iterations, learning rate 0.06, 15 maximum leaf nodes, minimum 40 samples per leaf, and L2 regularization 1.0 on raw features.
- **Eligibility-rate baseline:** the training churn rate assigned to every row under identical evaluation conditions.

Hyperparameters are fixed in source rather than tuned on test months. Simulation and fitting are cached by seed and customer count; capacity and selection changes reuse fixed predictions.

## Outreach metrics

For eligible cohort size \(N\) and capacity \(c\), seats are \(\lceil Nc\rceil\). Customers are ranked by descending predicted churn risk with customer ID as a stable tie-breaker.

- **Precision:** observed churners among selected customers ÷ selected customers.
- **Recall:** observed churners among selected customers ÷ all observed churners in that eligible cohort.
- **Lift:** precision ÷ the **same eligible cohort's observed churn rate**.
- **Below-cutoff churners:** all eligible observed churners minus selected observed churners.
- **Cumulative gains:** cumulative share of churners found as the contacted population increases. Random selection is the diagonal reference.
- **Brier score:** mean squared probability error; lower is better.
- **ROC AUC:** ranking across positive and negative outcomes.
- **PR AUC:** precision-recall ranking quality, useful with uncommon positives.

If a month has no positives, recall and lift are N/A. No other month's rate is substituted.

## Default measured findings

Seed 42, 2,000 customers, logistic regression, final labeled month 2025-05:

| Capacity | Eligible | Seats | Selected churners | Precision | Recall | Lift | Below cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | 1,066 | 54 | 4 of 36 | 7.41% | 11.11% | 2.19× | 32 |
| 15% | 1,066 | 160 | 11 of 36 | 6.88% | 30.56% | 2.04× | 25 |

Moving from 5% to 15% adds 106 outreach seats and finds seven additional observed churners. Precision falls slightly while recall rises. These are synthetic ranking measurements, not campaign outcomes.

Across test months 15–17, logistic regression has Brier score 0.0322, ROC AUC 0.6000, and PR AUC 0.0583. The tree ensemble has Brier score 0.0324, ROC AUC 0.5413, and PR AUC 0.0465. These modest discrimination results are intentionally visible and should not be oversold.

## Failure illustration and limitations

The Evaluation view creates a separate fictional low-score surge. Existing churners remain and additional churn is concentrated where the model expects safety. Scores stay fixed. At 15% capacity, recall falls from 30.56% to 16.34%, and Brier score rises from 0.0323 to 0.1782. This illustrates failure when a new churn mechanism differs from training history; it is not an observed result.

Real retention programs need campaign-response and causal analysis, temporal monitoring, privacy and fairness review, contact policy constraints, monetary analysis, and governance. This project makes none of those claims.
