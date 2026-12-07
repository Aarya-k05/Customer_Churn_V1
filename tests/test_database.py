import pandas as pd
import pytest
from sqlalchemy import text

from database import queries
from database.loader import ValidationError, load_dataset
from database.models import InvalidNameError, safe_dataset_name, schema_for

DS = "pytest_demo"


def test_names():
    assert safe_dataset_name("My Company 2024!") == "my_company_2024"
    assert schema_for("Telco Demo") == "ds_telco_demo"
    with pytest.raises(InvalidNameError):
        safe_dataset_name("1; DROP SCHEMA public")  # starts with a digit -> rejected
    with pytest.raises(InvalidNameError):
        safe_dataset_name("")


def test_load_counts_and_registry(engine, loaded):
    res, customers, preds = loaded
    assert (res.n_customers, res.n_predictions) == (len(customers), len(preds))
    reg = queries.list_datasets(engine)
    assert DS in set(reg["dataset_name"])
    info = queries.get_dataset_info(engine, DS)
    assert info["model_meta"]["model_type"] == "xgboost"
    assert info["model_meta"]["calibration"]["worst_decile_gap"] is None   # NaN became null, load did not crash
    assert queries.feature_columns(engine, DS)["categorical"] == ["contract", "internet_service"]


def test_reload_is_idempotent(engine, frames, loaded):
    customers, preds = frames
    load_dataset(engine, DS, customers.iloc[:100], preds.iloc[:100], model_meta={}, decision_config={})
    assert queries.overview_kpis(engine, DS)["customers"] == 100
    assert (queries.list_datasets(engine)["dataset_name"] == DS).sum() == 1


def test_failed_load_rolls_back(engine, frames, loaded):
    customers, preds = frames
    before = queries.overview_kpis(engine, DS)["customers"]
    bad = preds.copy(); bad.loc[0, "churn_probability"] = 1.7
    with pytest.raises(ValidationError):
        load_dataset(engine, DS, customers, bad)
    assert queries.overview_kpis(engine, DS)["customers"] == before   # previous version intact


@pytest.mark.parametrize("mutate,msg", [
    (lambda c, p: (c, p.assign(customer_id=p.customer_id.replace(p.customer_id[0], "ZZZ"))), "no matching customer"),
    (lambda c, p: (c.assign(customer_id="same"), p), "unique"),
    (lambda c, p: (c.drop(columns="churn"), p), "missing required"),
    (lambda c, p: (c.rename(columns={"contract": "Contract Type"}), p), "snake_case"),
    (lambda c, p: (c.assign(risk_tier="x"), p), "clash"),
    (lambda c, p: (c, p.assign(risk_tier="Extreme")), "risk_tier"),
])
def test_validation_errors(engine, frames, mutate, msg):
    c, p = mutate(*frames)
    with pytest.raises((ValidationError, InvalidNameError), match=msg):
        load_dataset(engine, "pytest_bad", c, p)


def test_constraints_and_view(engine, loaded):
    s = schema_for(DS)
    with engine.connect() as conn:
        cols = [r[0] for r in conn.execute(text(
            "SELECT column_name FROM information_schema.columns WHERE table_schema=:s AND table_name='customer_predictions'"),
            {"s": s})]
        assert {"customer_id", "churn", "tenure", "churn_probability", "risk_tier"} <= set(cols)
        assert cols.count("customer_id") == 1
        pk = conn.execute(text("SELECT count(*) FROM information_schema.table_constraints "
                               "WHERE table_schema=:s AND constraint_type='PRIMARY KEY'"), {"s": s}).scalar()
        assert pk == 2


def test_dashboard_queries(engine, loaded):
    _, customers, preds = loaded
    k = queries.overview_kpis(engine, DS)
    assert k["customers"] == len(customers)
    assert k["actual_churn_rate"] == pytest.approx(customers.churn.mean())
    assert k["high_risk"] == (preds.risk_tier == "High").sum()

    tiers = queries.tier_summary(engine, DS)
    assert list(tiers.risk_tier) == [t for t in ("Low", "Medium", "High") if t in set(preds.risk_tier)]

    seg = queries.churn_by_category(engine, DS, "contract")
    assert set(seg.segment) == set(customers.contract)
    assert seg.churn_rate.iloc[0] == pytest.approx(customers.groupby("contract").churn.mean().max())

    bands = queries.churn_by_numeric_band(engine, DS, "tenure", bands=4)
    assert bands.customers.sum() == len(customers) and len(bands) == 4

    top = queries.top_at_risk(engine, DS, tiers=["High"], limit=10)
    assert len(top) <= 10 and set(top.risk_tier) <= {"High"}
    assert top.expected_net_value.is_monotonic_decreasing

    d = queries.customer_detail(engine, DS, "C00001")
    assert d["customer_id"] == "C00001" and "churn_probability" in d
    assert queries.customer_detail(engine, DS, "nope") is None


def test_column_injection_blocked(engine, loaded):
    with pytest.raises(ValueError):
        queries.churn_by_category(engine, DS, 'contract" FROM x; DROP TABLE y; --')


def test_insight_table(engine, loaded):
    t = queries.insight_table(engine, DS, "strategy_comparison")
    assert list(t.strategy) == ["expected_profit", "capacity"] and pd.isna(t.precision.iloc[1])
    assert queries.insight_table(engine, DS, "does_not_exist").empty


def test_mid_transaction_failure_keeps_previous_version(engine, frames, loaded):
    """Fail AFTER the old schema was dropped and new tables written: Postgres DDL is transactional."""
    customers, preds = frames
    broken_insight = pd.DataFrame({"A b": [1], "a_b": [2]})   # both sanitise to 'a_b' -> CREATE TABLE fails
    with pytest.raises(Exception):
        load_dataset(engine, DS, customers.iloc[:10], preds.iloc[:10], insights={"x": broken_insight})
    assert queries.overview_kpis(engine, DS)["customers"] == len(customers)       # still the old 300
    assert not queries.insight_table(engine, DS, "strategy_comparison").empty     # old insights survived too
