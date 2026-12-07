import pytest

from database import queries
from database.queries import UnsafeSQLError, run_readonly_sql, validate_readonly_sql

S = "ds_pytest_demo"

OK = [
    "SELECT count(*) FROM customers",
    "select contract, avg(churn) from customers group by 1;",
    "WITH t AS (SELECT * FROM predictions) SELECT risk_tier, count(*) FROM t GROUP BY 1",
    "SELECT * FROM ds_pytest_demo.customers",
    "SELECT * FROM customers WHERE contract LIKE '%Month%'",
    "SELECT 'drop table x' AS harmless",          # keyword inside a string literal is fine
    "SELECT 7 % 3 AS m",
]
BAD = [
    "DROP TABLE customers", "DELETE FROM customers", "UPDATE customers SET churn = 0",
    "SELECT 1; DROP TABLE customers", "INSERT INTO customers VALUES (1)",
    "SELECT * INTO newtable FROM customers", "COPY customers TO '/tmp/x'",
    "SELECT * FROM ds_other_company.customers", "SELECT * FROM public.churn_datasets",
    "SELECT * FROM information_schema.tables", "SELECT * FROM pg_catalog.pg_user",
    "SELECT pg_sleep(100)", "SELECT set_config('search_path','public',false)",
    'SELECT * FROM "ds_other"."customers"', "SET ROLE postgres", "", "   ;  ",
    "WITH x AS (DELETE FROM customers RETURNING *) SELECT * FROM x",
    "SELECT * FROM customers /* hide */ ; DELETE FROM customers",
]


@pytest.mark.parametrize("sql", OK)
def test_allowed(sql):
    assert validate_readonly_sql(sql, S)


@pytest.mark.parametrize("sql", BAD)
def test_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(sql, S)


def test_execution(engine, loaded):
    _, customers, _ = loaded
    df = run_readonly_sql(engine, "pytest_demo", "SELECT count(*) AS n FROM customers")
    assert df.n.iloc[0] == len(customers)
    assert run_readonly_sql(engine, "pytest_demo", "SELECT 7 % 3 AS m").m.iloc[0] == 1
    like = run_readonly_sql(engine, "pytest_demo", "SELECT count(*) AS n FROM customers WHERE contract LIKE '%Month%'")
    assert like.n.iloc[0] == (customers.contract == "Month-to-month").sum()
    assert len(run_readonly_sql(engine, "pytest_demo", "SELECT * FROM customers", max_rows=5)) == 5


def test_cannot_see_other_dataset(engine, loaded, frames):
    from database.loader import load_dataset
    load_dataset(engine, "pytest_other", *frames)
    with pytest.raises(UnsafeSQLError):
        run_readonly_sql(engine, "pytest_demo", "SELECT * FROM ds_pytest_other.customers")
    # unqualified names resolve only inside the dataset's own schema
    assert run_readonly_sql(engine, "pytest_demo", "SELECT count(*) AS n FROM customers").n.iloc[0] == 300


def test_timeout(engine, loaded):
    with pytest.raises(Exception, match="timeout"):
        run_readonly_sql(engine, "pytest_demo",
                         "SELECT count(*) FROM generate_series(1, 500000000)", timeout_ms=200)
