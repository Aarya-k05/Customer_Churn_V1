# Customer Churn Intelligence Platform

Industry-agnostic churn analytics: **train in Colab, store in Postgres (Neon), explore in Streamlit**.
A RAG + SQL assistant is the next phase. IBM Telco is only the demo dataset.

```
Colab notebook ──► Google Drive ──► push_to_neon.ipynb ──► Neon PostgreSQL ──► Streamlit dashboard
 (ETL, training,     (CSVs, model,    (this repo's           (one schema          (reads only; never
  SHAP, thresholds)   configs)         database/ package)      per dataset)         trains or writes)
```

## Status

| Part | State |
|---|---|
| Colab ETL + model + SHAP + decision thresholds | Done and run on Telco (XGBoost, test ROC-AUC 0.847) |
| Postgres loader, schema, read-only queries, SQL guard | Built, **tested on PostgreSQL 16 with synthetic data** (59 tests) |
| Streamlit dashboard (5 pages) | Built, tested headlessly; AI Assistant page is a placeholder |
| Verified against your real Neon DB and real Telco files | **Not yet** (first run of `push_to_neon.ipynb` does this) |
| ETL as Python modules (`ingestion/`) | Not extracted yet (still in notebook sections 4-5) |
| RAG, LangChain, Gemini, Docker | Not started |

## Quick start

### 1. Secrets (once)
Never put the connection string in code, notebooks or Git.

- **Colab**: 🔑 Secrets → add `NEON_DATABASE_URL`, enable *Notebook access*.
- **Local**: `cp .env.example .env`, fill in `DATABASE_URL` (`.env` is git-ignored).
- **Streamlit Community Cloud**: App settings → Secrets → `DATABASE_URL = "..."`.

Neon's connection string (Dashboard → *Connect*) works as pasted; `sslmode=require` is added if missing.

### 2. Train in Colab
Open `notebooks/churn_platform_colab.ipynb`, run all. Outputs go to `MyDrive/churn_platform/<DATASET_NAME>/`.
Outputs are cleared in this copy; **clear outputs again before every commit**.

### 3. Push to Neon
Run `notebooks/push_to_neon.ipynb` in Colab (set `GITHUB_REPO` in its first cell). Or from a machine that has the files:

```bash
pip install -r requirements.txt
python -m database.loader --dataset telco_demo --dir ./churn_platform/telco_demo
```
The load is one transaction: it either fully replaces the dataset or changes nothing.

### 4. Dashboard
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```
Deploy: Streamlit Community Cloud → main file `app/dashboard.py` → add the `DATABASE_URL` secret.

## What gets created in Postgres

One Postgres **schema per dataset** (`ds_<name>`), which is also the isolation boundary between companies.

| Object | Contents |
|---|---|
| `public.churn_datasets` | registry: counts, churn rate, model metadata, decision config, data quality (JSONB) |
| `ds_<name>.customers` | cleaned features + actual `churn` (columns differ per company) |
| `ds_<name>.predictions` | probability, tier, contact flag, value, expected net value, top SHAP reasons |
| `ds_<name>.customer_predictions` | view joining the two: **what the SQL assistant should query** |
| `ds_<name>.shap_importance_by_column`, `strategy_comparison`, `model_comparison`, ... | model insights for dashboard and RAG |

## Layout

```
app/dashboard.py        Streamlit UI (reads Postgres only)
database/               connection.py (secrets), models.py (naming), loader.py (write), queries.py (read + SQL guard)
ml/                     decision.py, predict.py, explainability.py: scoring with the Colab-trained model
ingestion/, rag/        placeholders for the next phases
notebooks/              churn_platform_colab.ipynb (training), push_to_neon.ipynb (load)
tests/                  59 tests; DB tests use an embedded Postgres (pgserver) automatically
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
Set `TEST_DATABASE_URL` to use your own Postgres instead. **Never point it at your real Neon database**: the loader drops and recreates a dataset's schema.

## Things to know

- **Model files**: `churn_model.joblib` is a pickle. Only load files you produced. Install the same `scikit-learn` / `xgboost` versions listed in `model_meta.json` → `versions`, or scoring may fail or differ.
- **Thresholds and value numbers are placeholders** (contact cost, save rate, value multiplier) until set from the company's real figures in notebook section 0B. The dashboard says so wherever it shows money.
- **SHAP is association, not cause.** The UI labels it that way; keep it that way in the assistant.
- **Hardening before the AI assistant goes live.** `run_readonly_sql` already enforces SELECT-only, single statement, own-schema only, read-only transaction, 10 s timeout and a row cap, but the real boundary should be the database. Create a Neon role with SELECT on one schema and give the assistant only that connection string:
  ```sql
  CREATE ROLE churn_readonly LOGIN PASSWORD '<generate in Neon, never commit>';
  GRANT USAGE ON SCHEMA ds_telco_demo TO churn_readonly;
  GRANT SELECT ON ALL TABLES IN SCHEMA ds_telco_demo TO churn_readonly;
  ```
  (Re-run the grants after a reload: reloading recreates the schema.)

## Next
1. Run `push_to_neon.ipynb`, confirm counts and the dashboard on real data.
2. Extract the ETL into `ingestion/` with a parity test against the notebook.
3. RAG (LangChain, Gemini, embeddings, hybrid retrieval) and the SQL + RAG assistant.
4. Docker and deployment.
