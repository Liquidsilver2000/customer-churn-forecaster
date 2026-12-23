"""Accessible Plotly visualizations for the churn dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"


def style_figure(figure: go.Figure, height: int = 400) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 56, "r": 24, "t": 50, "b": 56},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=[CYAN, ORANGE, "#B7A6FF"],
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def gains_figure(curve: pd.DataFrame, selected_model: str, capacity: float) -> go.Figure:
    figure = go.Figure()
    random = curve.loc[curve["model"] == curve["model"].iloc[0]]
    figure.add_trace(
        go.Scatter(
            x=random["population_fraction"],
            y=random["random_recall"],
            mode="lines",
            name="Random selection · dotted",
            line={"color": MUTED, "dash": "dot", "width": 2},
            hoverinfo="skip",
        )
    )
    styles = {
        "Logistic regression": (CYAN, "solid"),
        "Tree ensemble": (ORANGE, "dash"),
    }
    for model_name, group in curve.groupby("model", sort=False):
        color, dash = styles.get(model_name, ("#B7A6FF", "dashdot"))
        width = 3 if model_name == selected_model else 2
        figure.add_trace(
            go.Scatter(
                x=group["population_fraction"],
                y=group["cumulative_recall"],
                mode="lines",
                name=f"{model_name} · {dash}",
                line={"color": color, "dash": dash, "width": width},
                customdata=group[["customers_contacted", "cumulative_churners"]],
                hovertemplate=(
                    "Top %{x:.1%} contacted<br>Recall %{y:.1%}"
                    "<br>Customers %{customdata[0]:,}<br>Churners %{customdata[1]:,}"
                    f"<extra>{model_name}</extra>"
                ),
            )
        )
    figure.add_vline(
        x=capacity,
        line_color=TEXT,
        line_dash="dot",
        annotation_text=f"Capacity {capacity:.0%}",
        annotation_font_color=TEXT,
    )
    figure.update_xaxes(title="Share of eligible customers contacted", tickformat=".0%")
    figure.update_yaxes(title="Share of all churners found", tickformat=".0%", range=[0, 1.02])
    return style_figure(figure)


def cohort_heatmap_figure(table: pd.DataFrame, selected_cohort: str, selected_month: str) -> go.Figure:
    months = (
        table[["month_index", "observed_month"]]
        .drop_duplicates()
        .sort_values("month_index")["observed_month"]
        .tolist()
    )
    cohorts = (
        table[["cohort_index", "cohort_month"]]
        .drop_duplicates()
        .sort_values("cohort_index")["cohort_month"]
        .tolist()
    )
    z = table.pivot(index="cohort_month", columns="observed_month", values="churn_rate").reindex(
        index=cohorts, columns=months
    )
    eligible = table.pivot(index="cohort_month", columns="observed_month", values="eligible").reindex(
        index=cohorts, columns=months
    )
    churners = table.pivot(index="cohort_month", columns="observed_month", values="churners").reindex(
        index=cohorts, columns=months
    )
    customdata = np.stack([eligible.to_numpy(), churners.to_numpy()], axis=-1)
    figure = go.Figure(
        go.Heatmap(
            z=z.to_numpy(),
            x=months,
            y=cohorts,
            customdata=customdata,
            colorscale=[[0, "#101827"], [0.45, "#1D8291"], [1, ORANGE]],
            colorbar={"title": "Churn rate", "tickformat": ".0%"},
            hovertemplate=(
                "Cohort %{y}<br>Observed %{x}<br>Next-month churn %{z:.2%}"
                "<br>Eligible %{customdata[0]:,}<br>Churners %{customdata[1]:,}<extra></extra>"
            ),
        )
    )
    if selected_cohort in cohorts and selected_month in months:
        figure.add_trace(
            go.Scatter(
                x=[selected_month],
                y=[selected_cohort],
                mode="markers",
                name="Selected cell · diamond",
                marker={
                    "size": 17,
                    "symbol": "diamond",
                    "color": "rgba(0,0,0,0)",
                    "line": {"color": TEXT, "width": 2.5},
                },
                hoverinfo="skip",
            )
        )
    figure.update_xaxes(title="Feature month", tickangle=-45)
    figure.update_yaxes(title="Acquisition cohort")
    return style_figure(figure, height=450)


def driver_figure(drivers: pd.DataFrame) -> go.Figure:
    ordered = drivers.sort_values("contribution")
    colors = [ORANGE if value > 0 else CYAN for value in ordered["contribution"]]
    figure = go.Figure(
        go.Bar(
            x=ordered["contribution"],
            y=ordered["feature"],
            orientation="h",
            marker={"color": colors},
            text=[f"{value:+.3f}" for value in ordered["contribution"]],
            textposition="outside",
            customdata=ordered[["scaled_value", "coefficient"]],
            hovertemplate=(
                "%{y}<br>Scaled value %{customdata[0]:.3f}"
                "<br>Coefficient %{customdata[1]:.3f}"
                "<br>Log-odds contribution %{x:+.3f}<extra></extra>"
            ),
        )
    )
    figure.add_vline(x=0, line_color=MUTED, line_width=1)
    figure.update_xaxes(title="Contribution to churn log-odds (+ raises risk)")
    figure.update_yaxes(title="")
    return style_figure(figure, height=400)


def usage_distribution_figure(labeled: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for split, color in (("train", CYAN), ("validation", "#B7A6FF"), ("test", ORANGE)):
        group = labeled.loc[labeled["split"] == split]
        figure.add_trace(
            go.Histogram(
                x=group["monthly_usage_hours"],
                name=split.title(),
                nbinsx=35,
                opacity=0.58,
                marker={"color": color},
                hovertemplate="Usage %{x:.1f} hours<br>Customer-months %{y:,}<extra></extra>",
            )
        )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title="Monthly usage (hours)")
    figure.update_yaxes(title="Customer-months")
    return style_figure(figure, height=350)
