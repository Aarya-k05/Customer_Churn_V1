"""Fixtures. Database tests use TEST_DATABASE_URL if set, else an embedded Postgres (pgserver).

NEVER point TEST_DATABASE_URL at your real Neon database: the loader drops and recreates
the dataset's schema.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from database.models import PREDICTION_COLUMNS


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    from sqlalchemy import create_engine

    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        try:
            import pgserver
        except ImportError:
            pytest.skip("set TEST_DATABASE_URL or `pip install pgserver` to run database tests")
        srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
        url = srv.get_uri()
    from database.connection import normalise_url
    eng = create_engine(normalise_url(url), pool_pre_ping=True)
    yield eng
    eng.dispose()


def make_frames(n: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = [f"C{i:05d}" for i in range(n)]
    tenure = rng.integers(0, 72, n)
    monthly = rng.normal(65, 25, n).clip(15, 120).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    logit = -1 + (contract == "Month-to-month") * 1.5 - tenure / 30 + (monthly - 65) / 60
    p = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < p).astype(int)
    customers = pd.DataFrame({"customer_id": ids, "churn": churn, "tenure": tenure,
                              "monthly_charges": monthly, "contract": contract,
                              "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n)})
    customers.loc[rng.choice(n, 3, replace=False), "monthly_charges"] = np.nan
    tier = np.where(p < 0.15, "Low", np.where(p < 0.55, "Medium", "High"))
    value = (monthly * 12).round(2)
    preds = pd.DataFrame({
        "customer_id": ids, "split": rng.choice(["test", "train_oof"], n, p=[0.2, 0.8]),
        "churn_probability": p.round(4), "risk_tier": tier, "flag_contact": (p >= 0.15).astype(int),
        "customer_value": value, "expected_net_value": (p * 0.3 * value - 25).round(2),
        "actual_churn": churn, "top_risk_factors": "tenure (+0.50); contract Month-to-month (+0.40)",
    })
    assert list(preds.columns) == list(PREDICTION_COLUMNS)
    return customers, preds


@pytest.fixture()
def frames():
    return make_frames()


META = {"dataset_name": "t", "model_type": "xgboost", "test_roc_auc": 0.84, "test_pr_auc": 0.66,
        "features": {"numeric": ["tenure", "monthly_charges"], "categorical": ["contract", "internet_service"]},
        "calibration": {"brier": 0.13, "worst_decile_gap": float("nan")},   # NaN on purpose
        "versions": {"sklearn": "x"}}
CFG = {"strategy": "expected_profit", "contact_threshold": 0.15, "high_tier_threshold": 0.55,
       "business_inputs": {"contact_cost": 25.0, "save_rate": 0.3, "value_column": "monthly_charges",
                           "value_multiplier": 12, "fallback_customer_value": 500.0}}


@pytest.fixture()
def loaded(engine, frames):
    from database.loader import load_dataset
    customers, preds = frames
    insights = {"strategy_comparison": pd.DataFrame({"strategy": ["expected_profit", "capacity"],
                                                    "threshold": [0.09, 0.66], "precision": [0.4, np.nan]})}
    res = load_dataset(engine, "pytest_demo", customers, preds, model_meta=META, decision_config=CFG,
                       data_quality={"warnings": []}, insights=insights)
    return res, customers, preds
