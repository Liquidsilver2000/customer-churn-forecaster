"""Streamlit smoke and guided-interaction tests for the real app entry point."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()


def click(app: AppTest, label: str) -> AppTest:
    return next(item for item in app.button if item.label == label).click().run()


def test_app_opens_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Customer Churn Forecaster"
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Outreach seats · count"] == "54"
    assert metrics["Precision · selected churner share"] == "7.41%"
    assert metrics["Recall · all churners found"] == "11.11%"
    assert metrics["Lift · versus eligible cohort"] == "2.19×"


def test_guided_capacity_change_uses_same_final_month():
    app = make_app()
    slider = next(item for item in app.slider if item.key == "capacity_pct")
    slider.set_value(15).run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Outreach seats · count"] == "160"
    assert metrics["Precision · selected churner share"] == "6.88%"
    assert metrics["Recall · all churners found"] == "30.56%"
    assert metrics["Lift · versus eligible cohort"] == "2.04×"
    text = "\n".join(item.value for item in app.markdown)
    assert "final labeled month 2025-05" in text


def test_reset_restores_default_data_selection_and_metrics():
    app = make_app()
    next(item for item in app.slider if item.key == "capacity_pct").set_value(25).run()
    app = click(app, "Open guided experiment")
    app = click(app, "Reset everything")
    assert not app.exception
    assert app.session_state["active_seed"] == 42
    assert app.session_state["active_customers"] == 2_000
    assert app.session_state["workflow"] == "1 · Inputs"
    assert str(app.session_state["selected_id"]).startswith("CUST-")
    assert next(item for item in app.slider if item.key == "capacity_pct").value == 5
    assert next(item for item in app.metric if item.label == "Outreach seats · count").value == "54"


def test_case_study_dialog_opens_with_dynamic_results():
    app = make_app()
    app = click(app, "View Case Study")
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "Executive summary" in markdown
    assert "54" in markdown
    assert "Measured results" in markdown
    assert "Guided experiment" in markdown
    app = click(app, "Close case study")
    assert not app.exception


def test_linked_analysis_view_renders_heatmap_list_and_drivers():
    app = make_app()
    app = click(app, "Inspect cohort and drivers")
    assert not app.exception
    assert app.session_state["workflow"] == "3 · Analysis"
    text = "\n".join(item.value for item in app.markdown)
    assert "Ranked outreach" in text
    assert "Logistic score drivers" in text


def test_comparison_and_export_view_is_populated():
    app = make_app()
    app = click(app, "Open guided experiment")
    assert not app.exception
    assert app.session_state["workflow"] == "5 · Compare"
    text = "\n".join(item.value for item in app.markdown)
    assert "adds **106 outreach seats**" in text
    assert "from **32** to **25**" in text
    filters = [item for item in app.selectbox if item.key == "result_filter"]
    assert len(filters) == 1
    filters[0].set_value("Selected for outreach").run()
    assert not app.exception
    assert any("54 rows" in item.value for item in app.markdown)
