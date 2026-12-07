"""Run the real Streamlit script headlessly against the test Postgres and check no page raises."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Customer Analytics", "Churn Predictions", "Model & Explainability", "AI Assistant"]


@pytest.fixture()
def app(engine, loaded, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", engine.url.render_as_string(hide_password=False))
    from database import connection
    connection._engine_for.cache_clear()
    import streamlit as st
    st.cache_data.clear(); st.cache_resource.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py"), default_timeout=60)
    at.run()
    return at


def _charts(app):
    return len(app.get("vega_lite_chart"))


def test_all_pages_render(app):
    assert not app.exception, app.exception
    app.sidebar.selectbox[0].select("pytest_demo").run()
    expect = {  # (min charts, min tables, min metrics)
        "Overview": (2, 0, 5), "Customer Analytics": (1, 1, 0), "Churn Predictions": (0, 1, 0),
        "Model & Explainability": (0, 1, 4), "AI Assistant": (0, 0, 0)}
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (page, [e.value for e in app.exception])
        charts, tables, metrics = expect[page]
        assert _charts(app) >= charts and len(app.dataframe) >= tables and len(app.metric) >= metrics, page


def test_analytics_numeric_mode(app):
    app.sidebar.selectbox[0].select("pytest_demo").run()
    app.sidebar.radio[0].set_value("Customer Analytics").run()
    app.radio[0].set_value("Numeric range").run()
    assert not app.exception and _charts(app) >= 1


def test_overview_numbers(app, loaded):
    _, customers, _ = loaded
    app.sidebar.selectbox[0].select("pytest_demo").run()
    labels = {m.label: m.value for m in app.metric}
    assert labels["Customers"] == f"{len(customers):,}"


def test_customer_lookup(app):
    app.sidebar.selectbox[0].select("pytest_demo").run()
    app.sidebar.radio[0].set_value("Churn Predictions").run()
    app.text_input[0].set_value("C00001").run()
    assert not app.exception
    assert any(m.label == "Churn probability" for m in app.metric)
    app.text_input[0].set_value("does-not-exist").run()
    assert any("No customer" in w.value for w in app.warning)
