"""Decision layer: turn a churn probability into a risk tier, a contact flag and an expected value.

Mirrors notebook sections 11, 14 and 16. Thresholds come from `decision_config.json`, which the
Colab notebook derives on out-of-fold training predictions. Changing cost / save rate only
changes expected_net_value here; re-deriving the thresholds needs the notebook (it needs the
out-of-fold predictions).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_decision_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    for key in ("contact_threshold", "high_tier_threshold", "business_inputs"):
        if key not in cfg:
            raise ValueError(f"decision_config is missing '{key}'")
    return cfg


def risk_tier(proba, cfg: dict) -> np.ndarray:
    p = np.asarray(proba, dtype=float)
    return np.where(p < cfg["contact_threshold"], "Low",
                    np.where(p < cfg["high_tier_threshold"], "Medium", "High"))


def expected_net_value(proba, value, cfg: dict) -> np.ndarray:
    b = cfg["business_inputs"]
    return np.asarray(proba, dtype=float) * b["save_rate"] * np.asarray(value, dtype=float) - b["contact_cost"]


def customer_value(features: pd.DataFrame, cfg: dict) -> pd.Series:
    """Value of saving each customer: value_column x multiplier, or the fallback for everyone."""
    b = cfg["business_inputs"]
    col = b.get("value_column")
    if col and col in features.columns:
        s = pd.to_numeric(features[col], errors="coerce")
        return s.fillna(s.median()) * b["value_multiplier"]
    return pd.Series(b["fallback_customer_value"], index=features.index, dtype=float)


def decide(proba: float, value: float, cfg: dict) -> dict:
    return {
        "churn_probability": round(float(proba), 4),
        "risk_tier": str(risk_tier([proba], cfg)[0]),
        "contact": bool(proba >= cfg["contact_threshold"]),
        "expected_net_value": round(float(expected_net_value(proba, value, cfg)), 2),
    }
