"""Score customers with the model trained in Colab.

    from ml.predict import ChurnScorer
    scorer = ChurnScorer("models/telco_demo")        # folder with churn_model.joblib + decision_config.json
    scored = scorer.score(new_customers_df)          # df must have the same feature columns as training

Training happens in Colab. The saved sklearn Pipeline contains imputation, scaling and encoding,
so raw (cleaned, snake_case) feature columns go straight in.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ml import decision
from ml.explainability import shap_values, top_reasons


class ChurnScorer:
    def __init__(self, model_dir: str | Path):
        import joblib

        d = Path(model_dir)
        self.pipe = joblib.load(d / "churn_model.joblib")
        self.cfg = decision.load_decision_config(d / "decision_config.json")
        self.meta = json.loads((d / "model_meta.json").read_text())
        feats = self.meta["features"]
        self.features: list[str] = list(feats["numeric"]) + list(feats["categorical"])

    def _check(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        return df[self.features]

    def score(self, df: pd.DataFrame, with_reasons: bool = True) -> pd.DataFrame:
        X = self._check(df)
        p = self.pipe.predict_proba(X)[:, 1]
        value = decision.customer_value(X, self.cfg)
        out = pd.DataFrame({
            "customer_id": df["customer_id"].astype(str).values if "customer_id" in df else range(len(df)),
            "churn_probability": p.round(4),
            "risk_tier": decision.risk_tier(p, self.cfg),
            "flag_contact": (p >= self.cfg["contact_threshold"]).astype(int),
            "customer_value": value.round(2).values,
            "expected_net_value": decision.expected_net_value(p, value.values, self.cfg).round(2),
        })
        if with_reasons:
            sv, names = shap_values(self.pipe, X)
            out["top_risk_factors"] = [top_reasons(r, names) for r in sv]
        return out
