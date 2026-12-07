"""Load a dataset produced by the Colab notebook into PostgreSQL (Neon).

    from database.connection import get_engine
    from database.loader import load_from_directory
    load_from_directory(get_engine(), "telco_demo", "/content/drive/MyDrive/churn_platform/telco_demo")

Command line:
    python -m database.loader --dataset telco_demo --dir ./churn_platform/telco_demo

Loading is all-or-nothing: everything happens in ONE transaction, so a failure leaves the
previous version of the dataset untouched. Re-running replaces the dataset (idempotent).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.models import (
    CUSTOMER_REQUIRED, INSIGHT_FILES, PREDICTION_COLUMNS, REGISTRY_TABLE, RISK_TIERS,
    check_column_names, safe_dataset_name, schema_for, sql_types_for,
)

REGISTRY_DDL = f"""
CREATE TABLE IF NOT EXISTS public.{REGISTRY_TABLE} (
    dataset_name      TEXT PRIMARY KEY,
    schema_name       TEXT NOT NULL,
    loaded_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    n_customers       BIGINT NOT NULL,
    n_predictions     BIGINT NOT NULL,
    churn_rate        DOUBLE PRECISION,
    model_meta        JSONB,
    decision_config   JSONB,
    data_quality      JSONB
)"""


class ValidationError(ValueError):
    pass


@dataclass
class LoadResult:
    dataset: str
    schema: str
    n_customers: int
    n_predictions: int
    insight_tables: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        s = (f"Loaded '{self.dataset}' into schema {self.schema}: "
             f"{self.n_customers:,} customers, {self.n_predictions:,} predictions, "
             f"{len(self.insight_tables)} insight tables")
        return s + (f" (not found, skipped: {', '.join(self.skipped)})" if self.skipped else "")


# ----------------------------------------------------------------------------- validation
def validate_frames(customers: pd.DataFrame, predictions: pd.DataFrame) -> None:
    errors: list[str] = []

    for col in CUSTOMER_REQUIRED:
        if col not in customers.columns:
            errors.append(f"customers is missing required column '{col}'")
    missing_p = [c for c in PREDICTION_COLUMNS if c not in predictions.columns]
    if missing_p:
        errors.append(f"predictions is missing columns {missing_p}")
    if errors:
        raise ValidationError("; ".join(errors))

    check_column_names(customers.columns)

    clash = sorted((set(customers.columns) & set(PREDICTION_COLUMNS)) - {"customer_id"})
    if clash:
        errors.append(f"customer feature columns clash with prediction columns: {clash}. "
                      "Rename them in the ETL (e.g. DROP_COLS) before loading.")
    if customers["customer_id"].isna().any() or customers["customer_id"].duplicated().any():
        errors.append("customers.customer_id must be unique and non-null")
    if predictions["customer_id"].isna().any() or predictions["customer_id"].duplicated().any():
        errors.append("predictions.customer_id must be unique and non-null")

    orphans = set(predictions["customer_id"].astype(str)) - set(customers["customer_id"].astype(str))
    if orphans:
        errors.append(f"{len(orphans)} predictions have no matching customer (e.g. {sorted(orphans)[:3]})")
    if predictions["churn_probability"].isna().any():
        errors.append("predictions.churn_probability contains nulls")
    elif not predictions["churn_probability"].between(0, 1).all():
        errors.append("predictions.churn_probability must be within [0, 1]")
    bad_tiers = set(predictions["risk_tier"].dropna().unique()) - set(RISK_TIERS)
    if bad_tiers:
        errors.append(f"unexpected risk_tier values {sorted(bad_tiers)}; expected {RISK_TIERS}")
    if not customers["churn"].isin([0, 1]).all():
        errors.append("customers.churn must be 0/1")

    if errors:
        raise ValidationError("; ".join(errors))


def _json_safe(obj):
    """NaN/Infinity are not valid JSON (Postgres JSONB rejects them): turn into null."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _dumps(obj) -> str | None:
    return None if obj is None else json.dumps(_json_safe(obj), allow_nan=False, default=str)


# ----------------------------------------------------------------------------- writing
def _safe_col(name) -> str:
    c = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_") or "col"
    return c if not c[0].isdigit() else f"c_{c}"


def _write(conn, df: pd.DataFrame, table: str, schema: str, dtype=None) -> None:
    chunk = max(1, 30000 // max(1, df.shape[1]))  # stay well below Postgres' 65,535 bind-parameter limit
    df.to_sql(table, conn, schema=schema, index=False, dtype=dtype or sql_types_for(df),
              method="multi", chunksize=chunk)


def load_dataset(
    engine: Engine,
    dataset_name: str,
    customers: pd.DataFrame,
    predictions: pd.DataFrame,
    model_meta: dict | None = None,
    decision_config: dict | None = None,
    data_quality: dict | None = None,
    insights: dict[str, pd.DataFrame] | None = None,
) -> LoadResult:
    dataset = safe_dataset_name(dataset_name)
    schema = schema_for(dataset)
    customers = customers.copy()
    predictions = predictions[list(PREDICTION_COLUMNS)].copy()
    customers["customer_id"] = customers["customer_id"].astype(str)
    predictions["customer_id"] = predictions["customer_id"].astype(str)
    validate_frames(customers, predictions)

    pred_cols = [c for c in PREDICTION_COLUMNS if c not in ("customer_id", "actual_churn")]
    view_select = ", ".join(["c.*"] + [f"p.{c}" for c in pred_cols])

    with engine.begin() as conn:
        conn.execute(text(REGISTRY_DDL))
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))

        _write(conn, customers, "customers", schema)
        _write(conn, predictions, "predictions", schema, dtype=PREDICTION_COLUMNS)
        conn.execute(text(f'ALTER TABLE "{schema}".customers ADD PRIMARY KEY (customer_id)'))
        conn.execute(text(f'ALTER TABLE "{schema}".predictions ADD PRIMARY KEY (customer_id)'))
        conn.execute(text(f'ALTER TABLE "{schema}".predictions ADD FOREIGN KEY (customer_id) '
                          f'REFERENCES "{schema}".customers (customer_id)'))
        conn.execute(text(f'CREATE INDEX ON "{schema}".predictions (risk_tier)'))
        conn.execute(text(f'CREATE INDEX ON "{schema}".predictions (expected_net_value DESC)'))
        conn.execute(text(
            f'CREATE VIEW "{schema}".customer_predictions AS SELECT {view_select} '
            f'FROM "{schema}".customers c JOIN "{schema}".predictions p USING (customer_id)'))

        written = []
        for table, frame in (insights or {}).items():
            safe = safe_dataset_name(table)
            frame = frame.copy()
            frame.columns = [_safe_col(c) for c in frame.columns]
            _write(conn, frame, safe, schema)
            written.append(safe)

        # verify before commit: if anything is off the whole load rolls back
        n_c = conn.execute(text(f'SELECT count(*) FROM "{schema}".customers')).scalar()
        n_p = conn.execute(text(f'SELECT count(*) FROM "{schema}".customer_predictions')).scalar()
        if n_c != len(customers) or n_p != len(predictions):
            raise ValidationError(f"row count mismatch after load: customers {n_c}/{len(customers)}, "
                                  f"joined predictions {n_p}/{len(predictions)}")

        conn.execute(text(f"""
            INSERT INTO public.{REGISTRY_TABLE}
              (dataset_name, schema_name, loaded_at, n_customers, n_predictions, churn_rate,
               model_meta, decision_config, data_quality)
            VALUES (:d, :s, now(), :nc, :np, :cr,
                    CAST(:mm AS JSONB), CAST(:dc AS JSONB), CAST(:dq AS JSONB))
            ON CONFLICT (dataset_name) DO UPDATE SET
              schema_name = EXCLUDED.schema_name, loaded_at = now(),
              n_customers = EXCLUDED.n_customers, n_predictions = EXCLUDED.n_predictions,
              churn_rate = EXCLUDED.churn_rate, model_meta = EXCLUDED.model_meta,
              decision_config = EXCLUDED.decision_config, data_quality = EXCLUDED.data_quality"""),
            {"d": dataset, "s": schema, "nc": int(n_c), "np": int(n_p),
             "cr": float(customers["churn"].mean()),
             "mm": _dumps(model_meta), "dc": _dumps(decision_config), "dq": _dumps(data_quality)})

    return LoadResult(dataset, schema, int(n_c), int(n_p), written)


# ----------------------------------------------------------------------------- from Drive folder
def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _read_insight(path: Path, index_name: str | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    first = str(df.columns[0])
    if index_name and (first.startswith("Unnamed") or first == ""):
        df = df.rename(columns={df.columns[0]: index_name})
    return df


def load_from_directory(engine: Engine, dataset_name: str, base_dir: str | Path) -> LoadResult:
    """Load the folder layout written by the Colab notebook: <base>/{processed,reports,models}."""
    base = Path(base_dir)
    cust_path = base / "processed" / "customers_clean.csv"
    pred_path = base / "reports" / "predictions.csv"
    for p in (cust_path, pred_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run the Colab notebook through section 14 first.")

    insights, skipped = {}, []
    for fname, (table, idx) in INSIGHT_FILES.items():
        path = base / "reports" / fname
        if path.exists():
            insights[table] = _read_insight(path, idx)
        else:
            skipped.append(fname)

    result = load_dataset(
        engine, dataset_name,
        customers=pd.read_csv(cust_path),
        predictions=pd.read_csv(pred_path),
        model_meta=_read_json(base / "models" / "model_meta.json"),
        decision_config=_read_json(base / "models" / "decision_config.json"),
        data_quality=_read_json(base / "processed" / "data_quality_report.json"),
        insights=insights,
    )
    result.skipped = skipped
    return result


def main() -> None:
    from database.connection import check_connection, get_engine

    ap = argparse.ArgumentParser(description="Load a Colab-produced dataset into PostgreSQL.")
    ap.add_argument("--dataset", required=True, help="dataset name, e.g. telco_demo")
    ap.add_argument("--dir", required=True, help="folder containing processed/, reports/, models/")
    args = ap.parse_args()

    engine = get_engine()
    print("Connected:", check_connection(engine))
    print(load_from_directory(engine, args.dataset, args.dir))


if __name__ == "__main__":
    main()
