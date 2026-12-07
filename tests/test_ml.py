import json

import numpy as np
import pandas as pd
import pytest

from ml import decision
from tests.conftest import CFG, META, make_frames


def test_decision_layer():
    p = np.array([0.05, 0.15, 0.30, 0.55, 0.90])
    assert list(decision.risk_tier(p, CFG)) == ["Low", "Medium", "Medium", "High", "High"]
    nv = decision.expected_net_value([0.5], [1000], CFG)[0]
    assert nv == pytest.approx(0.5 * 0.3 * 1000 - 25)
    d = decision.decide(0.9057, 780.0, CFG)
    assert d["risk_tier"] == "High" and d["contact"] is True
    feats = pd.DataFrame({"monthly_charges": [10.0, np.nan, 30.0]})
    assert list(decision.customer_value(feats, CFG)) == [120.0, 240.0, 360.0]   # NaN -> median
    fb = {"business_inputs": {**CFG["business_inputs"], "value_column": None}}
    assert list(decision.customer_value(feats, fb)) == [500.0] * 3


def test_scorer_roundtrip(tmp_path):
    """Train a small pipeline shaped like the notebook's, save it like section 15, score with ChurnScorer."""
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("shap")
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier
    from ml.predict import ChurnScorer

    customers, _ = make_frames(600, seed=3)
    num, cat = META["features"]["numeric"], META["features"]["categorical"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    pipe = Pipeline([("prep", prep), ("model", XGBClassifier(n_estimators=40, max_depth=3, verbosity=0))])
    pipe.fit(customers[num + cat], customers["churn"])

    joblib.dump(pipe, tmp_path / "churn_model.joblib")
    (tmp_path / "decision_config.json").write_text(json.dumps(CFG))
    (tmp_path / "model_meta.json").write_text(json.dumps(META, default=lambda o: None))

    scorer = ChurnScorer(tmp_path)
    out = scorer.score(customers.head(20))
    assert len(out) == 20 and out["churn_probability"].between(0, 1).all()
    assert set(out.risk_tier) <= {"Low", "Medium", "High"}
    assert out["top_risk_factors"].str.len().gt(0).any()
    assert (out.flag_contact == (out.churn_probability >= CFG["contact_threshold"]).astype(int)).all()
    with pytest.raises(ValueError, match="missing feature columns"):
        scorer.score(customers.drop(columns="tenure"))
