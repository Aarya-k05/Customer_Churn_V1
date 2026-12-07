"""SHAP reasons per customer. Mirrors notebook section 13/14.

SHAP describes what the MODEL relied on (associations), not proven causes of churn.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def encoded_feature_names(pipe) -> list[str]:
    prep = pipe.named_steps["prep"]
    return [n.split("__", 1)[1] for n in prep.get_feature_names_out()]


def original_column(encoded: str, features: list[str], categorical: list[str]) -> str:
    """Map an encoded feature (e.g. 'contract_Month-to-month') back to the CSV column ('contract')."""
    f = re.sub(r"^missingindicator_", "", encoded)
    if f in features:
        return f
    cands = [c for c in categorical if f.startswith(c + "_")]
    return max(cands, key=len) if cands else f


def shap_values(pipe, X: pd.DataFrame, background: pd.DataFrame | None = None) -> tuple[np.ndarray, list[str]]:
    """SHAP values (log-odds contributions) per encoded feature, for the positive (churn) class."""
    import shap  # imported lazily: heavy, and only needed for scoring

    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = encoded_feature_names(pipe)
    Xt = pd.DataFrame(prep.transform(X), columns=names)
    if model.__class__.__name__ == "LogisticRegression":
        if background is None:
            raise ValueError("LogisticRegression needs `background` (a sample of training rows)")
        bg = pd.DataFrame(prep.transform(background), columns=names)
        sv = shap.LinearExplainer(model, bg).shap_values(Xt)
    else:
        sv = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, names


def top_reasons(row_values: np.ndarray, names: list[str], k: int = 3) -> str:
    idx = np.argsort(row_values)[::-1][:k]
    return "; ".join(f"{names[i].replace('_', ' ')} (+{row_values[i]:.2f})" for i in idx if row_values[i] > 0)
