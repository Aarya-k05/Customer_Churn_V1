"""Simulates the Drive folder written by the Colab notebook, incl. CSVs saved WITH an unnamed index."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from database import queries
from database.loader import load_from_directory
from tests.conftest import CFG, META, make_frames

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def drive_folder(tmp_path):
    customers, preds = make_frames(250, seed=7)
    for d in ("processed", "reports", "models"):
        (tmp_path / d).mkdir()
    customers.to_csv(tmp_path / "processed/customers_clean.csv", index=False)
    preds.to_csv(tmp_path / "reports/predictions.csv", index=False)
    # notebook saves these with .to_csv(path) -> unnamed first column holding the index
    pd.DataFrame({"threshold": [0.09, 0.66], "precision": [0.398, np.nan], "profit_per_1000": [50759.0, 18157.0]},
                 index=["expected_profit", "capacity"]).to_csv(tmp_path / "reports/strategy_comparison_test.csv")
    pd.DataFrame({"roc_auc": [0.846, 0.8464]}, index=["logreg", "xgboost"]).to_csv(tmp_path / "reports/cv_model_comparison.csv")
    pd.DataFrame({"customers": [512, 674, 223], "actual_churn_rate": [0.033, 0.297, 0.704]},
                 index=pd.Index(["Low", "Medium", "High"], name="tier")).to_csv(tmp_path / "reports/risk_tier_validation.csv")
    pd.DataFrame({"feature": ["a"], "column": ["tenure"], "mean_abs_shap": [0.9]}).to_csv(
        tmp_path / "reports/shap_importance_by_column.csv", index=False)
    (tmp_path / "models/model_meta.json").write_text(json.dumps(META))      # json.dumps writes NaN literally, like the notebook
    (tmp_path / "models/decision_config.json").write_text(json.dumps(CFG))
    (tmp_path / "processed/data_quality_report.json").write_text(json.dumps({"warnings": ["demo"]}))
    return tmp_path, customers


def test_load_from_directory(engine, drive_folder):
    folder, customers = drive_folder
    res = load_from_directory(engine, "pytest_drive", folder)
    assert res.n_customers == len(customers)
    assert {"strategy_comparison", "model_comparison", "risk_tier_validation",
            "shap_importance_by_column"} <= set(res.insight_tables)
    assert "shap_segment_importance.csv" in res.skipped          # absent file is reported, not fatal
    strat = queries.insight_table(engine, "pytest_drive", "strategy_comparison")
    assert list(strat.strategy) == ["expected_profit", "capacity"]
    assert list(queries.insight_table(engine, "pytest_drive", "model_comparison").model) == ["logreg", "xgboost"]
    assert queries.get_dataset_info(engine, "pytest_drive")["data_quality"] == {"warnings": ["demo"]}


def test_missing_files_give_clear_error(engine, tmp_path):
    with pytest.raises(FileNotFoundError, match="Run the Colab notebook"):
        load_from_directory(engine, "pytest_drive", tmp_path)


def test_cli(engine, drive_folder):
    folder, customers = drive_folder
    env = {**os.environ, "DATABASE_URL": engine.url.render_as_string(hide_password=False), "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "database.loader", "--dataset", "pytest_cli", "--dir", str(folder)],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    assert r.returncode == 0, r.stderr
    assert f"{len(customers):,} customers" in r.stdout
    assert "password" not in r.stdout.lower() and env["DATABASE_URL"] not in r.stdout + r.stderr
