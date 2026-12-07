"""Names, naming rules and column definitions shared by the loader and the queries.

Layout in PostgreSQL (one Postgres *schema* per dataset/company => logical isolation):

    public.churn_datasets                registry: one row per dataset, with model metadata (JSONB)
    ds_<dataset>.customers               cleaned customer features + actual churn (columns vary per company)
    ds_<dataset>.predictions             churn probability, risk tier, value, SHAP reasons
    ds_<dataset>.customer_predictions    VIEW joining the two (what the SQL assistant should query)
    ds_<dataset>.shap_importance_by_column, shap_segment_importance, strategy_comparison,
                 model_comparison, risk_tier_validation, threshold_sensitivity   (model insights)
"""
from __future__ import annotations

import re

import pandas as pd
from sqlalchemy import types as sqltypes

SCHEMA_PREFIX = "ds_"
REGISTRY_TABLE = "churn_datasets"

_DATASET_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_COLUMN_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

CUSTOMER_REQUIRED = ("customer_id", "churn")

# name -> (SQL type, nullable)
PREDICTION_COLUMNS: dict[str, sqltypes.TypeEngine] = {
    "customer_id": sqltypes.Text(),
    "split": sqltypes.Text(),
    "churn_probability": sqltypes.Float(),
    "risk_tier": sqltypes.Text(),
    "flag_contact": sqltypes.Integer(),
    "customer_value": sqltypes.Float(),
    "expected_net_value": sqltypes.Float(),
    "actual_churn": sqltypes.Integer(),
    "top_risk_factors": sqltypes.Text(),
}
RISK_TIERS = ("Low", "Medium", "High")

# csv file in reports/ -> (table name, name for an unnamed index column, if the CSV was saved with one)
INSIGHT_FILES: dict[str, tuple[str, str | None]] = {
    "shap_importance_by_column.csv": ("shap_importance_by_column", None),
    "shap_segment_importance.csv": ("shap_segment_importance", None),
    "strategy_comparison_test.csv": ("strategy_comparison", "strategy"),
    "cv_model_comparison.csv": ("model_comparison", "model"),
    "risk_tier_validation.csv": ("risk_tier_validation", "tier"),
    "threshold_sensitivity_save_rate.csv": ("threshold_sensitivity", None),
}


class InvalidNameError(ValueError):
    pass


def safe_dataset_name(name: str) -> str:
    """'My Company 2024' -> 'my_company_2024'. Raises if the result is not a safe identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not _DATASET_RE.match(cleaned):
        raise InvalidNameError(
            f"Dataset name {name!r} must start with a letter and be at most 41 characters of a-z, 0-9, _"
        )
    return cleaned


def schema_for(dataset: str) -> str:
    return SCHEMA_PREFIX + safe_dataset_name(dataset)


def check_column_names(columns) -> None:
    """Customer columns become SQL identifiers; the ETL produces snake_case, verify it."""
    bad = [c for c in columns if not _COLUMN_RE.match(str(c))]
    if bad:
        raise InvalidNameError(f"Column names must be snake_case (a-z, 0-9, _). Offending: {bad[:10]}")


def sql_types_for(df: pd.DataFrame) -> dict[str, sqltypes.TypeEngine]:
    out: dict[str, sqltypes.TypeEngine] = {}
    for col, dtype in df.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            out[col] = sqltypes.Boolean()
        elif pd.api.types.is_integer_dtype(dtype):
            out[col] = sqltypes.BigInteger()
        elif pd.api.types.is_float_dtype(dtype):
            out[col] = sqltypes.Float()
        else:
            out[col] = sqltypes.Text()
    return out
