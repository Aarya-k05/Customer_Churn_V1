"""Read-only analytics queries used by the dashboard (and later by the SQL assistant).

Safety rules:
  * schema names come from `schema_for()` (validated); column names are checked against the
    real catalog before being quoted into SQL; values are always bound parameters.
  * `run_readonly_sql` is the ONLY entry point for free-form SQL. It is for the LLM assistant:
    SELECT-only, one statement, own-schema only, read-only transaction, timeout, row cap.
    This is defence in depth; the real boundary should be a Postgres role that has SELECT
    on the dataset's schema only (see README, "Hardening").
"""
from __future__ import annotations

import re

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.models import REGISTRY_TABLE, RISK_TIERS, safe_dataset_name, schema_for


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _read(engine: Engine, sql: str, params: dict | None = None) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn, params=params or {})


# ----------------------------------------------------------------------------- registry / metadata
def list_datasets(engine: Engine) -> pd.DataFrame:
    exists = _read(engine, "SELECT to_regclass(:t) IS NOT NULL AS ok", {"t": f"public.{REGISTRY_TABLE}"})
    if not bool(exists["ok"].iloc[0]):
        return pd.DataFrame(columns=["dataset_name", "loaded_at", "n_customers", "n_predictions", "churn_rate"])
    return _read(engine, f"""SELECT dataset_name, loaded_at, n_customers, n_predictions, churn_rate
                             FROM public.{REGISTRY_TABLE} ORDER BY loaded_at DESC""")


def get_dataset_info(engine: Engine, dataset: str) -> dict:
    df = _read(engine, f"SELECT * FROM public.{REGISTRY_TABLE} WHERE dataset_name = :d",
               {"d": safe_dataset_name(dataset)})
    if df.empty:
        raise KeyError(f"dataset '{dataset}' is not loaded")
    return df.iloc[0].to_dict()


def feature_columns(engine: Engine, dataset: str) -> dict[str, list[str]]:
    """{'numeric': [...], 'categorical': [...]} from the model metadata stored at load time."""
    feats = (get_dataset_info(engine, dataset).get("model_meta") or {}).get("features") or {}
    return {"numeric": list(feats.get("numeric", [])), "categorical": list(feats.get("categorical", []))}


def insight_table(engine: Engine, dataset: str, table: str) -> pd.DataFrame:
    schema = schema_for(dataset)
    if table not in {r for r in _tables(engine, schema)}:
        return pd.DataFrame()
    return _read(engine, f"SELECT * FROM {_q(schema)}.{_q(table)}")


def _tables(engine: Engine, schema: str) -> list[str]:
    df = _read(engine, "SELECT table_name FROM information_schema.tables WHERE table_schema = :s", {"s": schema})
    return df["table_name"].tolist()


def _checked_column(engine: Engine, dataset: str, column: str) -> str:
    df = _read(engine, """SELECT column_name FROM information_schema.columns
                          WHERE table_schema = :s AND table_name = 'customers'""", {"s": schema_for(dataset)})
    if column not in set(df["column_name"]):
        raise ValueError(f"unknown column '{column}'")
    return _q(column)


# ----------------------------------------------------------------------------- dashboard queries
def overview_kpis(engine: Engine, dataset: str) -> dict:
    s = _q(schema_for(dataset))
    df = _read(engine, f"""
        SELECT count(*)                                         AS customers,
               avg(actual_churn)::float8                        AS actual_churn_rate,
               avg(churn_probability)::float8                   AS avg_predicted_churn,
               count(*) FILTER (WHERE risk_tier = 'High')       AS high_risk,
               count(*) FILTER (WHERE flag_contact = 1)         AS flagged_for_contact,
               coalesce(sum(expected_net_value) FILTER (WHERE flag_contact = 1), 0)::float8
                                                                AS expected_net_value_if_contacted
        FROM {s}.predictions""")
    return df.iloc[0].to_dict()


def tier_summary(engine: Engine, dataset: str) -> pd.DataFrame:
    s = _q(schema_for(dataset))
    df = _read(engine, f"""
        SELECT risk_tier, count(*) AS customers,
               avg(churn_probability)::float8 AS avg_predicted,
               avg(actual_churn)::float8      AS actual_churn_rate
        FROM {s}.predictions GROUP BY risk_tier""")
    order = {t: i for i, t in enumerate(RISK_TIERS)}
    return df.sort_values("risk_tier", key=lambda c: c.map(order)).reset_index(drop=True)


def churn_by_category(engine: Engine, dataset: str, column: str, min_customers: int = 1) -> pd.DataFrame:
    col, s = _checked_column(engine, dataset, column), _q(schema_for(dataset))
    return _read(engine, f"""
        SELECT {col} AS segment, count(*) AS customers, avg(churn)::float8 AS churn_rate
        FROM {s}.customers GROUP BY {col} HAVING count(*) >= :m ORDER BY churn_rate DESC""",
                 {"m": min_customers})


def churn_by_numeric_band(engine: Engine, dataset: str, column: str, bands: int = 5) -> pd.DataFrame:
    col, s = _checked_column(engine, dataset, column), _q(schema_for(dataset))
    df = _read(engine, f"""
        WITH b AS (SELECT {col}::float8 AS v, churn, ntile(:n) OVER (ORDER BY {col}) AS band
                   FROM {s}.customers WHERE {col} IS NOT NULL)
        SELECT band, min(v) AS low, max(v) AS high, count(*) AS customers, avg(churn)::float8 AS churn_rate
        FROM b GROUP BY band ORDER BY band""", {"n": int(bands)})
    df["range"] = [f"{lo:,.4g} to {hi:,.4g}" for lo, hi in zip(df["low"], df["high"])]
    return df


def top_at_risk(engine: Engine, dataset: str, tiers: list[str] | None = None,
                min_probability: float = 0.0, limit: int = 100) -> pd.DataFrame:
    s = _q(schema_for(dataset))
    tiers = [t for t in (tiers or RISK_TIERS) if t in RISK_TIERS]
    return _read(engine, f"""
        SELECT customer_id, risk_tier, churn_probability, flag_contact, customer_value,
               expected_net_value, actual_churn, top_risk_factors
        FROM {s}.predictions
        WHERE risk_tier = ANY(:tiers) AND churn_probability >= :p
        ORDER BY expected_net_value DESC LIMIT :lim""",
                 {"tiers": tiers, "p": float(min_probability), "lim": int(limit)})


def customer_detail(engine: Engine, dataset: str, customer_id: str) -> dict | None:
    s = _q(schema_for(dataset))
    df = _read(engine, f"SELECT * FROM {s}.customer_predictions WHERE customer_id = :c", {"c": str(customer_id)})
    return None if df.empty else df.iloc[0].to_dict()


# ----------------------------------------------------------------------------- free-form SQL (for the assistant)
class UnsafeSQLError(ValueError):
    pass


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|do|execute|merge|vacuum|"
    r"analyze|set|reset|lock|listen|notify|refresh|comment|into|pg_sleep|pg_read_file|pg_read_binary_file|"
    r"lo_import|lo_export|dblink|set_config|current_setting|pg_terminate_backend|pg_cancel_backend)\b", re.I)
_FOREIGN_SCOPE = re.compile(r"\b(information_schema|pg_[a-z_]+|public|ds_[a-z0-9_]+)\b", re.I)


def _strip_literals_and_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_readonly_sql(sql: str, schema: str) -> str:
    """Return the cleaned statement or raise UnsafeSQLError."""
    stripped = _strip_literals_and_comments(sql).strip().rstrip(";").strip()
    if not stripped:
        raise UnsafeSQLError("empty query")
    if ";" in stripped:
        raise UnsafeSQLError("only a single statement is allowed")
    if not re.match(r"^(select|with)\b", stripped, re.I):
        raise UnsafeSQLError("only SELECT queries are allowed")
    if '"' in stripped:
        raise UnsafeSQLError("quoted identifiers are not allowed; use plain lower-case names")
    m = _FORBIDDEN.search(stripped)
    if m:
        raise UnsafeSQLError(f"keyword '{m.group(0)}' is not allowed")
    for m in _FOREIGN_SCOPE.finditer(stripped):
        if m.group(0).lower() != schema.lower():
            raise UnsafeSQLError(f"access to '{m.group(0)}' is not allowed; query only this dataset's tables")
    # strip comments but keep string literals for execution
    clean = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    clean = re.sub(r"--[^\n]*", " ", clean)
    return clean.strip().rstrip(";").strip()


def run_readonly_sql(engine: Engine, dataset: str, sql: str, max_rows: int = 500,
                     timeout_ms: int = 10_000) -> pd.DataFrame:
    schema = schema_for(dataset)
    clean = validate_readonly_sql(sql, schema)
    wrapped = f"SELECT * FROM (\n{clean}\n) AS q LIMIT {int(max_rows)}"
    with engine.connect() as conn:
        with conn.begin():
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            conn.exec_driver_sql(f'SET LOCAL search_path = "{schema}"')
            # `%` must be doubled: the driver treats it as a parameter marker when params are passed
            res = conn.exec_driver_sql(wrapped.replace("%", "%%"), ())
            return pd.DataFrame(res.fetchall(), columns=list(res.keys()))
