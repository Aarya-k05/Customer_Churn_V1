"""Database connection for Neon / any PostgreSQL.

The connection string is a secret. It is read from (in order):
  1. the DATABASE_URL (or NEON_DATABASE_URL) environment variable
  2. a local .env file (development only; git-ignored)
  3. Streamlit secrets (Streamlit Community Cloud)
  4. Colab Secrets (key: NEON_DATABASE_URL)

It is never printed or logged. Use `describe_url()` / `check_connection()` for safe output.
"""
from __future__ import annotations

import os
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine, make_url

ENV_KEYS = ("DATABASE_URL", "NEON_DATABASE_URL")


class DatabaseConfigError(RuntimeError):
    """Raised when no usable connection string can be found."""


def _from_env() -> str | None:
    for key in ENV_KEYS:
        if os.environ.get(key):
            return os.environ[key]
    return None


def _from_dotenv() -> str | None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return None
    path = find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)
    return _from_env()


def _from_streamlit() -> str | None:
    try:
        import streamlit as st

        for key in ENV_KEYS:
            if key in st.secrets:
                return str(st.secrets[key])
    except Exception:  # no secrets file / not running under streamlit
        pass
    return None


def _from_colab() -> str | None:
    try:
        from google.colab import userdata

        return userdata.get("NEON_DATABASE_URL")
    except Exception:  # not in Colab, or secret missing / access not granted
        return None


def normalise_url(raw: str) -> URL:
    """Accept postgres:// and postgresql:// URLs and force the psycopg2 driver.

    Adds sslmode=require for Neon hosts when it is missing (Neon rejects plain connections).
    """
    raw = raw.strip().strip("'\"")
    if raw.startswith("psql "):  # Neon's UI sometimes shows: psql 'postgresql://...'
        raw = raw[5:].strip().strip("'\"")
    url = make_url(raw)
    if url.drivername in ("postgres", "postgresql"):
        url = url.set(drivername="postgresql+psycopg2")
    if url.drivername != "postgresql+psycopg2":
        raise DatabaseConfigError(f"Unsupported database driver '{url.drivername}'. Use a PostgreSQL URL.")
    if url.host and "neon.tech" in url.host and "sslmode" not in url.query:
        url = url.update_query_dict({"sslmode": "require"})
    return url


def get_database_url() -> URL:
    raw = _from_env() or _from_dotenv() or _from_streamlit() or _from_colab()
    if not raw:
        raise DatabaseConfigError(
            "No database connection string found. Set DATABASE_URL (env var or .env), "
            "Streamlit secret DATABASE_URL, or Colab secret NEON_DATABASE_URL."
        )
    return normalise_url(raw)


def describe_url(url: URL) -> str:
    """Safe-to-print summary: never includes the user or password."""
    return f"{url.host or 'local socket'}/{url.database}"


@lru_cache(maxsize=4)
def _engine_for(url_str: str) -> Engine:
    url = make_url(url_str)
    return create_engine(
        url,
        pool_pre_ping=True,   # Neon suspends idle compute; this transparently reconnects
        pool_recycle=300,
        pool_size=3,
        max_overflow=2,
        connect_args={"connect_timeout": 30},  # allow for a cold start
    )


def get_engine(url: str | URL | None = None) -> Engine:
    """Return a shared SQLAlchemy engine. With no argument the URL is discovered (see module doc)."""
    resolved = normalise_url(url) if isinstance(url, str) else (url or get_database_url())
    # render_as_string(hide_password=False) is needed to build the engine; it is never printed.
    return _engine_for(resolved.render_as_string(hide_password=False))


def check_connection(engine: Engine) -> dict:
    """Run a trivial query and return non-sensitive facts about the server."""
    with engine.connect() as conn:
        version = conn.execute(text("SHOW server_version")).scalar()
        db = conn.execute(text("SELECT current_database()")).scalar()
    return {"ok": True, "database": db, "server_version": version, "target": describe_url(engine.url)}
