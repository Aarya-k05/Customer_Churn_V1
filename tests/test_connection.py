import pytest

from database.connection import DatabaseConfigError, describe_url, get_database_url, normalise_url

FAKE = "postgresql://alice:s3cretPW@ep-cool-name-123.ap-southeast-1.aws.neon.tech/neondb"


def test_normalise_variants():
    for raw in (FAKE, FAKE.replace("postgresql://", "postgres://"), f"psql '{FAKE}'", f'"{FAKE}"'):
        u = normalise_url(raw)
        assert u.drivername == "postgresql+psycopg2" and u.host.endswith("neon.tech")
        assert u.query["sslmode"] == "require"          # added for Neon when missing


def test_existing_sslmode_kept():
    u = normalise_url(FAKE + "?sslmode=verify-full")
    assert u.query["sslmode"] == "verify-full"


def test_rejects_other_databases():
    with pytest.raises(DatabaseConfigError):
        normalise_url("mysql://u:p@h/db")


def test_describe_never_leaks_credentials():
    text = describe_url(normalise_url(FAKE))
    assert "alice" not in text and "s3cretPW" not in text and "neondb" in text


def test_missing_config_message(monkeypatch, tmp_path):
    for k in ("DATABASE_URL", "NEON_DATABASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)                           # no .env here
    with pytest.raises(DatabaseConfigError, match="DATABASE_URL"):
        get_database_url()


def test_env_var_is_used(monkeypatch):
    monkeypatch.setenv("NEON_DATABASE_URL", FAKE)
    assert get_database_url().host.startswith("ep-cool-name")
