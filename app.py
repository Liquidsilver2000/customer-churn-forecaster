"""Streamlit dashboard for the fictional Customer Churn Forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import (
    FEATURE_COLUMNS,
    build_modeling_table,
    censored_mask,
    generate_customer_months,
)
from src.evaluation import (
    cohort_heatmap_table,
    gains_curve,
    model_comparison,
    monthly_outreach_metrics,
    outreach_metrics,
    stress_shift_check,
)
from src.model import combine_predictions, score_drivers, train_models
from src.visualization import (
    cohort_heatmap_figure,
    driver_figure,
    gains_figure,
    usage_distribution_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    MODEL_COLUMNS,
    filter_results,
    rank_outreach,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = [
    "1 · Inputs",
    "2 · Preparation",
    "3 · Analysis",
    "4 · Evaluation",
    "5 · Compare",
]

st.set_page_config(
    page_title="Customer Churn Forecaster",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
    max-width:980px;
}
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.25rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .simulation-label {
        font-size: 10.5px;
        padding: 7px 12px;
    }
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84);
    --cyan: #42DCE8; --orange: #FFAD66; --heading: #F4F8FB;
    --muted: #A9BACA; --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border);
    border-radius: 999px; padding: 0.25rem 0.72rem; font-size: 0.77rem;
    font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] {
    color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.small-muted { color: var(--muted); font-size: 0.87rem; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] {
        width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;
    }
    [data-testid="stRadio"] > div { flex-direction: column; }
    h1 { font-size: 2.35rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating customer histories and fitting chronological models…")
def load_run(seed: int, n_customers: int):
    """Cache simulation and fitting by data inputs, never by outreach capacity."""
    monthly = generate_customer_months(seed=seed, n_customers=n_customers)
    labeled = build_modeling_table(monthly)
    artifacts = train_models(labeled, seed=seed)
    scored = combine_predictions(labeled, artifacts)
    return monthly, labeled, artifacts, scored


def percentage(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value:.2%}"


def numeric(value: float, suffix: str = "") -> str:
    return "N/A" if not np.isfinite(value) else f"{value:.2f}{suffix}"


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_customers = int(st.session_state.customers_input)
    st.session_state.selected_id = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_customers = defaults["n_customers"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.customers_input = defaults["n_customers"]
    st.session_state.model_choice = defaults["model"]
    st.session_state.capacity_pct = int(defaults["capacity"] * 100)
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_id = None
    st.session_state.selected_cohort = defaults["selected_cohort"]
    st.session_state.selected_month = defaults["selected_month"]
    st.session_state.cohort_select = defaults["selected_cohort"]
    st.session_state.month_select = defaults["selected_month"]


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False
    st.session_state.pop("cohort_map", None)


def select_customer() -> None:
    st.session_state.selected_id = st.session_state.customer_select


def select_cell() -> None:
    st.session_state.selected_cohort = st.session_state.cohort_select
    st.session_state.selected_month = st.session_state.month_select
    st.session_state.selected_id = None


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_customers", DEFAULT_SETTINGS["n_customers"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("show_case", False),
    ("selected_id", None),
    ("selected_cohort", DEFAULT_SETTINGS["selected_cohort"]),
    ("selected_month", DEFAULT_SETTINGS["selected_month"]),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Customer histories change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[1_000, 2_000, 4_000, 6_000],
        index=1,
        format_func=lambda value: f"{value:,} customers × 18 months",
        key="customers_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.selectbox("Outreach model", options=list(MODEL_COLUMNS)[:2], key="model_choice")
    st.slider(
        "Outreach capacity",
        min_value=1,
        max_value=30,
        value=5,
        step=1,
        format="%d%%",
        key="capacity_pct",
        help="Contact the highest-risk share of eligible customers in the selected month.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 2,000 customers, logistic regression, and 5% capacity.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional customers only. Outreach metrics describe ranking quality; they do not "
        "estimate prevented churn, retained revenue, or campaign impact."
    )

monthly, labeled, artifacts, scored = load_run(
    int(st.session_state.active_seed), int(st.session_state.active_customers)
)
model_name = st.session_state.model_choice
probability_column = MODEL_COLUMNS[model_name]
capacity = st.session_state.capacity_pct / 100
final_month = int(labeled["month_index"].max())
final = scored.loc[scored["month_index"] == final_month].copy()
final["predicted_churn_risk"] = final[probability_column]
ranked_final = rank_outreach(final, probability_column, capacity)
truth = final["churn_next_month"]
current = outreach_metrics(truth, final["predicted_churn_risk"], capacity)
at_15 = outreach_metrics(truth, final["predicted_churn_risk"], 0.15)
heatmap = cohort_heatmap_table(labeled)

cell_matches = heatmap.loc[
    (heatmap["cohort_month"] == st.session_state.selected_cohort)
    & (heatmap["month_index"] == st.session_state.selected_month)
]
if cell_matches.empty:
    st.session_state.selected_cohort = str(heatmap["cohort_month"].iloc[0])
    st.session_state.selected_month = int(heatmap["month_index"].iloc[0])

cell = scored.loc[
    (scored["cohort_month"] == st.session_state.selected_cohort)
    & (scored["month_index"] == st.session_state.selected_month)
].copy()
cell["predicted_churn_risk"] = cell[probability_column]
ranked_cell = rank_outreach(cell, probability_column, capacity)
if not ranked_cell.empty and st.session_state.selected_id not in set(ranked_cell["customer_id"]):
    st.session_state.selected_id = str(ranked_cell["customer_id"].iloc[0])
selected = ranked_cell.loc[ranked_cell["customer_id"] == st.session_state.selected_id].iloc[0]


@st.dialog("Customer Churn Forecaster · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    """Keyboard-accessible case study derived from the current fixed run."""
    at_05 = outreach_metrics(truth, final["predicted_churn_risk"], 0.05)
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks which customers a fictional retention team should "
        f"prioritize for outreach. In the final labeled month, {final['observed_month'].iloc[0]}, "
        f"the {model_name.lower()} selects {current['outreach_seats']:,} of "
        f"{current['eligible_count']:,} eligible customers at {capacity:.0%} capacity. "
        f"Precision is {percentage(current['precision'])}, recall is {percentage(current['recall'])}, "
        f"and lift is {numeric(current['lift'], '×')} over the eligible cohort churn rate."
    )
    st.markdown("## Problem")
    st.write(
        "Outreach capacity is limited. Ranking by predicted next-month churn can concentrate "
        "observed churners in the contacted group, but it does not show that contact prevents "
        "churn. The experiment therefore reports precision, recall, and lift—not saved customers "
        "or retained revenue."
    )
    st.markdown("## Data")
    st.write(
        f"The fixed run simulates {st.session_state.active_customers:,} fictional customers over "
        f"18 months with seed {st.session_state.active_seed}. Monthly features include balances, "
        f"usage, active days, complaints, incidents, tenure, and one-month changes. A row at "
        f"month t is eligible only when the customer remains active after t and churn at t+1 is "
        f"observed. Exit-month and censored rows are excluded from labels."
    )
    st.markdown("## Method")
    st.write(
        "Months 1–11 train a standardized logistic regression and a histogram gradient-boosting "
        "ensemble. Months 12–14 are validation; months 15–17 are the reserved test period. "
        "Preprocessing statistics are learned on training months only. A constant training-rate "
        "baseline is evaluated on the same records. The final labeled month is reserved for the "
        "guided 5% versus 15% comparison."
    )
    st.markdown("## Measured results")
    comparison = pd.DataFrame([at_05, at_15])
    display = comparison[
        [
            "capacity",
            "outreach_seats",
            "selected_churners",
            "precision",
            "recall",
            "lift",
            "below_cutoff_churners",
        ]
    ].copy()
    display["capacity"] = display["capacity"].map(lambda value: f"{value:.0%}")
    for column in ("precision", "recall"):
        display[column] = display[column].map(percentage)
    display["lift"] = display["lift"].map(lambda value: numeric(value, "×"))
    display.columns = [
        "Capacity",
        "Outreach seats",
        "Churners selected",
        "Precision",
        "Recall",
        "Lift",
        "Churners below cutoff",
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    st.write(
        f"The final eligible cohort contains {current['total_churners']:,} observed churners, "
        f"an eligible cohort churn rate of {percentage(current['eligible_churn_rate'])}. Lift uses "
        f"that same cohort rate as its denominator."
    )
    st.markdown("## Limitations")
    st.write(
        "The simulator defines relationships that real customer data may not follow. It has no "
        "campaign response, pricing changes, protected attributes, external economic data, or "
        "deployment history. Repeated customer-months are expected; chronological order, not "
        "independent customers, defines the partitions. No causal or prevented-churn claim is made."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"Moving from 5% to 15% changes outreach from {at_05['outreach_seats']:,} to "
        f"{at_15['outreach_seats']:,} seats on the same final month. At 5%, "
        f"{at_05['below_cutoff_churners']:,} churners fall below the cutoff; at 15%, "
        f"{at_15['below_cutoff_churners']:,} remain below it. Use the cumulative-gains chart and "
        f"ranked list to see who crosses that line."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Customer Churn Forecaster")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a retention decision: which customers should a fictional '
        "team contact first, and how many observed churners remain below the outreach cutoff?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare top 5% and top 15% outreach.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed run · seed {st.session_state.active_seed} · '
    f"{st.session_state.active_customers:,} customers · {model_name} · capacity {capacity:.0%} · "
    f"final labeled month {final['observed_month'].iloc[0]}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Outreach at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Outreach seats · count",
        f"{current['outreach_seats']:,}",
        delta=f"{current['outreach_seats'] - at_15['outreach_seats']:+,} vs 15% capacity",
        delta_color="off",
    )
    kpi2.metric(
        "Precision · selected churner share",
        percentage(current["precision"]),
        delta=f"{(current['precision'] - at_15['precision']) * 100:+.2f} pp vs 15% capacity",
        delta_color="off",
    )
    kpi3.metric(
        "Recall · all churners found",
        percentage(current["recall"]),
        delta=f"{(current['recall'] - at_15['recall']) * 100:+.2f} pp vs 15% capacity",
        delta_color="off",
    )
    kpi4.metric(
        "Lift · versus eligible cohort",
        numeric(current["lift"], "×"),
        delta=f"{current['lift'] - at_15['lift']:+.2f}× vs 15% capacity",
        delta_color="off",
        help="Precision divided by the observed churn rate in this eligible final-month cohort.",
    )

    st.subheader("Cumulative gains on the final labeled month")
    curve = gains_curve(
        truth,
        {
            "Logistic regression": final["logistic_probability"],
            "Tree ensemble": final["tree_probability"],
        },
    )
    st.plotly_chart(gains_figure(curve, model_name, capacity))
    st.markdown(
        f"**What this means:** the top {capacity:.0%} contains {current['selected_churners']:,} "
        f"of {current['total_churners']:,} observed churners. {current['below_cutoff_churners']:,} "
        f"churners fall below the cutoff. Random selection would find about {capacity:.0%} of "
        f"churners at the same capacity. This measures ranking quality only; it does not show "
        f"how outreach changes customer behavior."
    )
    with st.expander("Table alternative · cumulative gains"):
        fractions = [0.01, 0.05, 0.15, 0.25, 0.50, 1.0]
        rows = []
        for model, group in curve.groupby("model", sort=False):
            for fraction in fractions:
                index = min(round(fraction * (len(group) - 1)), len(group) - 1)
                row = group.iloc[index]
                rows.append(
                    {
                        "Model": model,
                        "Population contacted": f"{row['population_fraction']:.0%}",
                        "Customers contacted": int(row["customers_contacted"]),
                        "Churners found": int(row["cumulative_churners"]),
                        "Cumulative recall": percentage(row["cumulative_recall"]),
                        "Random recall": percentage(row["random_recall"]),
                    }
                )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("The fixed experiment")
        st.write(
            "Only **Generate fixed sample** regenerates histories. Capacity, cohort, customer, "
            "and filter changes reuse fixed model predictions. The 5% and 15% scenarios always "
            "rank the same eligible final-month customers."
        )
    with right:
        st.subheader("Selected customer")
        st.write(
            f"**{selected['customer_id']}** · {selected['observed_month']} · predicted churn risk "
            f"{selected['predicted_churn_risk']:.2%} · outreach rank {int(selected['outreach_rank']):,}."
        )
        st.button("Inspect cohort and drivers", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → chronological preparation")
    st.write(
        "Each preview row is a fictional customer-month. Features observed at month t are "
        "paired with attrition at t+1 only when the customer is active after t and that next "
        "month is observed. There are no post-exit activity records."
    )
    preview_columns = [
        "customer_id",
        "cohort_month",
        "observed_month",
        "tenure_months",
        "account_balance",
        "monthly_usage_hours",
        "active_days_30",
        "complaints_90d",
        "service_incidents_90d",
        "churn_during_month",
    ]
    st.dataframe(
        monthly.sort_values(["customer_id", "month_index"]).head(15)[preview_columns],
        hide_index=True,
        width="stretch",
        column_config={
            "account_balance": st.column_config.NumberColumn("Balance (USD)", format="$%.2f"),
            "monthly_usage_hours": st.column_config.NumberColumn("Usage (hours)", format="%.1f"),
            "churn_during_month": st.column_config.NumberColumn("Exit this month (0/1)"),
        },
    )
    quality_left, quality_right = st.columns([1, 1.5])
    with quality_left:
        st.markdown("### Partition and quality checks")
        split_quality = (
            labeled.groupby("split", observed=True)
            .agg(
                labeled_rows=("customer_id", "size"),
                customers=("customer_id", "nunique"),
                observed_churn_rate=("churn_next_month", "mean"),
            )
            .reindex(["train", "validation", "test"])
            .reset_index()
        )
        split_quality["observed_churn_rate"] = split_quality["observed_churn_rate"].map(percentage)
        split_quality.columns = ["Partition", "Labeled rows", "Customers", "Next-month churn rate"]
        st.dataframe(split_quality, hide_index=True, width="stretch")
        st.write(
            f"Raw monthly records: **{len(monthly):,}** · eligible labeled rows: **{len(labeled):,}** · "
            f"censored active rows dropped: **{int(censored_mask(monthly).sum()):,}** · "
            f"exit-month rows excluded: **{int(monthly['churn_during_month'].sum()):,}**."
        )
        preceding_count = int(labeled["month_index"].lt(labeled["label_month_index"]).sum())
        st.write(
            f"Feature months preceding labels: **{preceding_count:,} of {len(labeled):,}** · "
            f"missing raw values: **{int(monthly.isna().sum().sum())}**."
        )
        st.caption(
            "Generation includes noisy service incidents, usage trends, balances, customer "
            "frailty, and no missingness. Preprocessing can impute unexpected numeric missingness "
            "using training medians. Empty months and no-positive targets return N/A where undefined."
        )
    with quality_right:
        st.plotly_chart(usage_distribution_figure(labeled))

    st.subheader("Train-only numeric transformation")
    st.write(
        "Median imputation, centering, and scaling are learned on months 1–11 only. Validation "
        "and test months use those frozen statistics. The tree ensemble receives the raw features."
    )
    statistics = artifacts.preprocessor.training_statistics().copy()
    for column in ("train_median", "train_mean", "train_scale"):
        statistics[column] = statistics[column].map(lambda value: f"{value:,.4f}")
    statistics.columns = ["Feature", "Train median", "Train mean", "Train scale"]
    st.dataframe(statistics, hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: logistic regression treats each standardized predictor as additive "
        "on the churn log-odds scale. That makes individual rankings explainable, but it can miss "
        "nonlinear interactions between incidents, complaints, and declining engagement."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → linked cohort and outreach list")
    st.write(
        "Choose an acquisition cohort and feature month. The heatmap diamond, ranked list, "
        "selected-customer detail, and logistic driver chart update together independently of color."
    )
    cohort_options = (
        heatmap[["cohort_index", "cohort_month"]]
        .drop_duplicates()
        .sort_values("cohort_index")["cohort_month"]
        .tolist()
    )
    month_options = heatmap[["month_index", "observed_month"]].drop_duplicates().sort_values("month_index")
    cohort_col, month_col = st.columns(2)
    cohort_col.selectbox(
        "Acquisition cohort",
        options=cohort_options,
        index=cohort_options.index(st.session_state.selected_cohort),
        key="cohort_select",
        on_change=select_cell,
    )
    month_col.selectbox(
        "Feature month",
        options=month_options["month_index"].tolist(),
        index=month_options["month_index"].tolist().index(st.session_state.selected_month),
        format_func=lambda value: month_options.loc[
            month_options["month_index"] == value, "observed_month"
        ].iloc[0],
        key="month_select",
        on_change=select_cell,
    )
    st.plotly_chart(
        cohort_heatmap_figure(
            heatmap,
            st.session_state.selected_cohort,
            cell["observed_month"].iloc[0],
        )
    )
    with st.expander("Table alternative · cohort-month churn rates"):
        table = heatmap[["cohort_month", "observed_month", "eligible", "churners", "churn_rate"]].copy()
        table["churn_rate"] = table["churn_rate"].map(percentage)
        table.columns = ["Cohort", "Feature month", "Eligible", "Churners", "Next-month churn rate"]
        st.dataframe(table, hide_index=True, width="stretch")

    st.markdown(
        f"### Ranked outreach · {st.session_state.selected_cohort} cohort · "
        f"{cell['observed_month'].iloc[0]} feature month"
    )
    cell_metrics = outreach_metrics(cell["churn_next_month"], cell[probability_column], capacity)
    st.write(
        f"{cell_metrics['eligible_count']:,} eligible customers · {cell_metrics['outreach_seats']:,} "
        f"outreach seats · {cell_metrics['selected_churners']:,} selected churners · "
        f"lift {numeric(cell_metrics['lift'], '×')}."
    )
    options = ranked_cell["customer_id"].tolist()
    selected_index = options.index(st.session_state.selected_id)
    st.selectbox(
        "Selected customer",
        options=options,
        index=selected_index,
        key="customer_select",
        on_change=select_customer,
    )
    selected = ranked_cell.loc[ranked_cell["customer_id"] == st.session_state.selected_id].iloc[0]
    list_left, detail_right = st.columns([1.35, 0.85])
    with list_left:
        outreach_list = (
            ranked_cell[
                [
                    "outreach_rank",
                    "customer_id",
                    "selected_for_outreach",
                    "predicted_churn_risk",
                    "churn_next_month",
                    "complaints_90d",
                    "monthly_usage_hours",
                    "tenure_months",
                ]
            ]
            .head(50)
            .copy()
        )
        outreach_list["predicted_churn_risk"] = outreach_list["predicted_churn_risk"].map(percentage)
        outreach_list.columns = [
            "Rank",
            "Customer",
            "Contact",
            "Predicted churn risk",
            "Observed churn",
            "Complaints",
            "Usage hours",
            "Tenure months",
        ]
        st.dataframe(outreach_list, hide_index=True, width="stretch")
        st.caption("Top 50 rows shown; exports contain the full final-month ranking.")
    with detail_right:
        st.markdown("### Customer detail")
        contact_label = "CONTACT" if selected["selected_for_outreach"] else "BELOW CUTOFF"
        outcome_label = "Churn" if selected["churn_next_month"] else "No churn"
        rank_label = f"Rank {int(selected['outreach_rank']):,} at {capacity:.0%}"
        st.markdown(
            f"<div class='decision-callout'><strong>{selected['customer_id']}</strong><br>"
            f"Predicted churn risk · <strong>{selected['predicted_churn_risk']:.2%}</strong><br>"
            f"{rank_label} · <strong>{contact_label}</strong><br>"
            f"Observed next month · <strong>{outcome_label}</strong></div>",
            unsafe_allow_html=True,
        )
        details = pd.DataFrame(
            {
                "Predictor": [
                    "Account balance",
                    "Monthly usage",
                    "Active days",
                    "Complaints",
                    "Service incidents",
                    "Tenure",
                    "Usage change",
                    "Balance change",
                ],
                "Value": [
                    f"${selected['account_balance']:,.2f}",
                    f"{selected['monthly_usage_hours']:.1f} hours",
                    f"{int(selected['active_days_30'])} days",
                    f"{int(selected['complaints_90d'])}",
                    f"{int(selected['service_incidents_90d'])}",
                    f"{int(selected['tenure_months'])} months",
                    f"{selected['usage_change_1m']:+.1%}",
                    f"{selected['balance_change_1m']:+.1%}",
                ],
            }
        )
        st.dataframe(details, hide_index=True, width="stretch")

    st.markdown("### Logistic score drivers")
    drivers, intercept, reconstructed = score_drivers(selected, artifacts)
    st.plotly_chart(driver_figure(drivers))
    st.write(
        f"The logistic score starts at intercept **{intercept:+.4f}**. Standardized feature "
        f"contributions sum to **{drivers['contribution'].sum():+.4f}**, producing log-odds "
        f"**{intercept + drivers['contribution'].sum():+.4f}** and probability "
        f"**{reconstructed:.2%}**. Positive contributions raise churn log-odds. This explanation "
        f"is logistic even when the tree ensemble supplies the outreach ranking."
    )
    with st.expander("Table alternative · exact score drivers"):
        display = drivers.copy()
        for column in ("scaled_value", "coefficient", "contribution"):
            display[column] = display[column].map(lambda value: f"{value:+.5f}")
        display.columns = [
            "Feature",
            "Customer value",
            "Scaled value",
            "Coefficient",
            "Log-odds contribution",
        ]
        st.dataframe(display, hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → probability and outreach quality")
    st.write(
        "Validation covers months 12–14; the reserved test period covers months 15–17. Every "
        "model is evaluated on identical eligible customer-months. PR AUC is especially useful "
        "when churn is uncommon; ROC AUC measures ranking across all positives and negatives."
    )
    comparison = pd.concat(
        [
            model_comparison(artifacts.predictions, "validation"),
            model_comparison(artifacts.predictions, "test"),
        ],
        ignore_index=True,
    )
    display = comparison.copy()
    display["eligible_churn_rate"] = display["eligible_churn_rate"].map(percentage)
    for column in ("brier", "roc_auc", "pr_auc"):
        display[column] = display[column].map(lambda value: numeric(value))
    display.columns = [
        "Model",
        "Partition",
        "Rows",
        "Churners",
        "Eligible churn rate",
        "Brier",
        "ROC AUC",
        "PR AUC",
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption("Brier: lower is better. ROC AUC and PR AUC: higher is better; undefined values show N/A.")

    st.markdown("### Independent monthly outreach checks · 15% capacity")
    monthly_metrics = monthly_outreach_metrics(
        scored.loc[scored["split"] == "test"], probability_column, 0.15
    )
    monthly_display = monthly_metrics[
        [
            "observed_month",
            "eligible_count",
            "total_churners",
            "outreach_seats",
            "selected_churners",
            "precision",
            "recall",
            "lift",
        ]
    ].copy()
    for column in ("precision", "recall"):
        monthly_display[column] = monthly_display[column].map(percentage)
    monthly_display["lift"] = monthly_display["lift"].map(lambda value: numeric(value, "×"))
    monthly_display.columns = [
        "Feature month",
        "Eligible",
        "Churners",
        "Seats",
        "Selected churners",
        "Precision",
        "Recall",
        "Lift",
    ]
    st.dataframe(monthly_display, hide_index=True, width="stretch")
    st.caption(
        "Each month uses its own eligible cohort churn rate. If a month has no positives, recall "
        "and lift are N/A rather than infinite or silently calculated from another month."
    )

    st.subheader("A case where the method performs poorly")
    stress, stressed = stress_shift_check(
        truth, final["predicted_churn_risk"], 0.15, st.session_state.active_seed
    )
    observed_row = stress.iloc[0]
    stressed_row = stress.iloc[1]
    stress_left, stress_right = st.columns([1.2, 1])
    with stress_left:
        st.write(
            "A ranking can fail when a new churn mechanism differs from the training history. "
            "In this separate fictional low-score surge, existing churners remain and additional "
            "churn is concentrated where the model expects safety. Fixed scores and the same 15% "
            "cutoff are then evaluated against the shifted outcomes."
        )
        observed_lift = numeric(observed_row["lift"], "×")
        stressed_lift = numeric(stressed_row["lift"], "×")
        st.write(
            f"Precision changes from **{percentage(observed_row['precision'])}** to "
            f"**{percentage(stressed_row['precision'])}**, recall from "
            f"**{percentage(observed_row['recall'])}** to **{percentage(stressed_row['recall'])}**, "
            f"and lift from **{observed_lift}** to **{stressed_lift}**. Brier score worsens from "
            f"**{observed_row['brier']:.3f}** to **{stressed_row['brier']:.3f}**. The old ranking "
            f"would miss many of the new churners."
        )
    with stress_right:
        stress_display = stress[
            [
                "scenario",
                "eligible_churn_rate",
                "selected_churners",
                "below_cutoff_churners",
                "precision",
                "recall",
                "lift",
                "brier",
            ]
        ].copy()
        for column in ("eligible_churn_rate", "precision", "recall"):
            stress_display[column] = stress_display[column].map(percentage)
        stress_display["lift"] = stress_display["lift"].map(lambda value: numeric(value, "×"))
        stress_display["brier"] = stress_display["brier"].map(lambda value: f"{value:.4f}")
        stress_display.columns = [
            "Scenario",
            "Churn rate",
            "Selected churners",
            "Below cutoff",
            "Precision",
            "Recall",
            "Lift",
            "Brier",
        ]
        st.dataframe(stress_display, hide_index=True, width="stretch")
        st.caption(
            f"Stress scenario contains {int(stressed.sum()):,} fictional churners; "
            "it is not an observed result."
        )

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → top 5% versus top 15%")
    st.write(
        "Both scenarios reuse the same final-month customers, outcomes, and fixed predictions. "
        "Only outreach capacity changes. Precision can fall as more customers are contacted, "
        "while recall usually rises because fewer churners remain below the cutoff."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 2,000 customers · logistic regression · 5% capacity",
    )
    scenario_capacities = sorted({0.05, 0.15, capacity})
    scenarios = pd.DataFrame(
        [
            {
                "scenario": f"{value:.0%}" + (" · current" if value == capacity else ""),
                **outreach_metrics(truth, final["predicted_churn_risk"], value),
            }
            for value in scenario_capacities
        ]
    )
    scenario_display = scenarios[
        [
            "scenario",
            "outreach_seats",
            "selected_churners",
            "precision",
            "recall",
            "lift",
            "below_cutoff_churners",
        ]
    ].copy()
    for column in ("precision", "recall"):
        scenario_display[column] = scenario_display[column].map(percentage)
    scenario_display["lift"] = scenario_display["lift"].map(lambda value: numeric(value, "×"))
    scenario_display.columns = [
        "Outreach capacity",
        "Seats",
        "Selected churners",
        "Precision",
        "Recall",
        "Lift",
        "Churners below cutoff",
    ]
    st.dataframe(scenario_display, hide_index=True, width="stretch")

    at_05 = outreach_metrics(truth, final["predicted_churn_risk"], 0.05)
    st.markdown(
        f"**Plain-language reading:** moving from 5% to 15% adds "
        f"**{at_15['outreach_seats'] - at_05['outreach_seats']:,} outreach seats** and reduces "
        f"churners below the cutoff from **{at_05['below_cutoff_churners']:,}** to "
        f"**{at_15['below_cutoff_churners']:,}**. Recall changes from **{percentage(at_05['recall'])}** "
        f"to **{percentage(at_15['recall'])}**. This does not mean any churn was prevented."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_customers": int(st.session_state.active_customers),
        "model": model_name,
        "capacity": capacity,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success("No settings changed: this is the default 5% scenario with seed 42 and 2,000 customers.")

    st.markdown("### Selected customer across capacities")
    customer_scenarios = []
    for scenario_capacity in scenario_capacities:
        scenario_ranking = rank_outreach(cell, probability_column, scenario_capacity)
        customer = scenario_ranking.loc[scenario_ranking["customer_id"] == st.session_state.selected_id].iloc[
            0
        ]
        customer_scenarios.append(
            {
                "Outreach capacity": f"{scenario_capacity:.0%}",
                "Rank": int(customer["outreach_rank"]),
                "Decision": "Contact" if customer["selected_for_outreach"] else "Below cutoff",
                "Predicted churn risk": f"{customer['predicted_churn_risk']:.2%}",
            }
        )
    st.write(
        f"**{st.session_state.selected_id}** keeps the same score in the "
        f"{st.session_state.selected_cohort} / {cell['observed_month'].iloc[0]} cell."
    )
    st.dataframe(pd.DataFrame(customer_scenarios), hide_index=True, width="stretch")

    st.subheader("Export the final-month ranking")
    st.selectbox(
        "Filter eligible customers",
        ["All eligible customers", "Selected for outreach", "Below outreach cutoff", "Observed churners"],
        key="result_filter",
    )
    filtered = filter_results(ranked_final, st.session_state.result_filter)
    if filtered.empty:
        st.info(
            "No records match this filter. Choose another filter for a populated CSV; "
            "an empty export keeps its header."
        )
    st.write(
        f"**{len(filtered):,} rows** ready to export. Scores and outreach flags reflect the current settings."
    )
    export_settings = {
        **current_settings,
        "final_feature_month": final["observed_month"].iloc[0],
        "result_filter": st.session_state.result_filter,
        "selected_customer_id": st.session_state.selected_id,
        "selected_cohort": st.session_state.selected_cohort,
        "selected_feature_month": cell["observed_month"].iloc[0],
        "feature_columns": FEATURE_COLUMNS,
        "probability_column": probability_column,
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered ranking · CSV",
        data=results_to_csv(filtered),
        file_name="customer_churn_outreach_ranking.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="customer_churn_reproducible_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Customer Churn Forecaster. "
    "Fictional data and educational simulation only; no prevented-churn, revenue, or deployment claims."
)
