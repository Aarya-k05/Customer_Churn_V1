"""Customer Churn Intelligence: Streamlit dashboard.

Run:  streamlit run app/dashboard.py
Reads from PostgreSQL only (nothing is trained or scored here). Connection string: see database/connection.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `database`, `ml` importable

import altair as alt
import pandas as pd
import streamlit as st

from database import queries
from database.connection import DatabaseConfigError, get_engine
from database.models import RISK_TIERS

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📉", layout="wide")
TIER_COLORS = alt.Scale(domain=list(RISK_TIERS), range=["#4c9f70", "#e0a030", "#d64545"])


# ----------------------------------------------------------------------------- cached data access
@st.cache_resource
def engine():
    return get_engine()


@st.cache_data(ttl=300, show_spinner=False)
def cached(fn_name: str, dataset: str | None = None, **kwargs):
    fn = getattr(queries, fn_name)
    return fn(engine(), dataset, **kwargs) if dataset is not None else fn(engine(), **kwargs)


def fmt_pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.1%}"


# ----------------------------------------------------------------------------- pages
def page_overview(ds: str, info: dict):
    k = cached("overview_kpis", ds)
    cfg = info.get("decision_config") or {}
    biz = cfg.get("business_inputs", {})

    c = st.columns(5)
    c[0].metric("Customers", f"{int(k['customers']):,}")
    c[1].metric("Actual churn rate", fmt_pct(k["actual_churn_rate"]))
    c[2].metric("High-risk customers", f"{int(k['high_risk']):,}")
    c[3].metric("Flagged for contact", f"{int(k['flagged_for_contact']):,}")
    c[4].metric("Est. net value of contacting flagged", f"{k['expected_net_value_if_contacted']:,.0f}")
    if biz:
        st.caption(
            f"Value estimate uses contact cost **{biz.get('contact_cost')}** and save rate "
            f"**{biz.get('save_rate')}**. Unless you replaced them with your company's numbers these are "
            "placeholders, so treat the value as illustrative.")

    left, right = st.columns(2)
    tiers = cached("tier_summary", ds)
    with left:
        st.subheader("Customers by risk tier")
        st.altair_chart(alt.Chart(tiers).mark_bar().encode(
            x=alt.X("risk_tier:N", sort=list(RISK_TIERS), title=None), y=alt.Y("customers:Q", title="customers"),
            color=alt.Color("risk_tier:N", scale=TIER_COLORS, legend=None),
            tooltip=["risk_tier", "customers"]), width="stretch")
    with right:
        st.subheader("Do the tiers mean something?")
        st.altair_chart(alt.Chart(tiers).mark_bar().encode(
            x=alt.X("risk_tier:N", sort=list(RISK_TIERS), title=None),
            y=alt.Y("actual_churn_rate:Q", title="actual churn rate", axis=alt.Axis(format="%")),
            color=alt.Color("risk_tier:N", scale=TIER_COLORS, legend=None),
            tooltip=["risk_tier", alt.Tooltip("actual_churn_rate:Q", format=".1%")]), width="stretch")
        st.caption("A useful model shows actual churn rising clearly from Low to High. "
                   "Includes training customers scored out-of-fold, so no customer was scored by a model that saw them.")

    warnings = (info.get("data_quality") or {}).get("warnings") or []
    for w in warnings:
        st.warning(w)


def page_analytics(ds: str, info: dict):
    feats = cached("feature_columns", ds)
    base = float(info["churn_rate"])
    st.caption(f"Overall churn rate: **{fmt_pct(base)}**. Bars above that line churn more than average.")
    rule = alt.Chart(pd.DataFrame({"y": [base]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")

    kind = st.radio("Break down by", ["Category", "Numeric range"], horizontal=True)
    if kind == "Category":
        if not feats["categorical"]:
            st.info("No categorical columns in this dataset.")
            return
        col = st.selectbox("Column", feats["categorical"])
        data = cached("churn_by_category", ds, column=col, min_customers=1)
        bars = alt.Chart(data).mark_bar().encode(
            x=alt.X("segment:N", sort="-y", title=col), y=alt.Y("churn_rate:Q", axis=alt.Axis(format="%")),
            tooltip=["segment", "customers", alt.Tooltip("churn_rate:Q", format=".1%")])
        st.altair_chart(bars + rule, width="stretch")
        st.dataframe(data.assign(churn_rate=data["churn_rate"].map(fmt_pct)), hide_index=True, width="stretch")
    else:
        if not feats["numeric"]:
            st.info("No numeric columns in this dataset.")
            return
        col = st.selectbox("Column", feats["numeric"])
        n = st.slider("Number of bands (equal-sized groups)", 3, 10, 5)
        data = cached("churn_by_numeric_band", ds, column=col, bands=n)
        bars = alt.Chart(data).mark_bar().encode(
            x=alt.X("range:N", sort=list(data["range"]), title=col), y=alt.Y("churn_rate:Q", axis=alt.Axis(format="%")),
            tooltip=["range", "customers", alt.Tooltip("churn_rate:Q", format=".1%")])
        st.altair_chart(bars + rule, width="stretch")
    st.caption("These are observed rates in your data, not causal effects.")


def page_predictions(ds: str, info: dict):
    c1, c2, c3 = st.columns([2, 2, 1])
    tiers = c1.multiselect("Risk tier", list(RISK_TIERS), default=["High"])
    min_p = c2.slider("Minimum churn probability", 0.0, 1.0, 0.0, 0.05)
    limit = c3.number_input("Max rows", 10, 5000, 200, step=50)
    df = cached("top_at_risk", ds, tiers=tiers, min_probability=min_p, limit=int(limit))
    st.write(f"**{len(df):,}** customers shown, sorted by expected net value (highest first).")
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "churn_probability": st.column_config.ProgressColumn("churn probability", min_value=0, max_value=1, format="%.2f"),
        "flag_contact": st.column_config.CheckboxColumn("contact?"),
        "top_risk_factors": st.column_config.TextColumn("top risk factors", width="large")})
    st.download_button("Download as CSV", df.to_csv(index=False).encode(), f"{ds}_predictions.csv", "text/csv")

    st.divider()
    st.subheader("Look up one customer")
    cid = st.text_input("Customer ID")
    if cid:
        d = cached("customer_detail", ds, customer_id=cid.strip())
        if d is None:
            st.warning("No customer with that ID in this dataset.")
        else:
            m = st.columns(4)
            m[0].metric("Churn probability", f"{d['churn_probability']:.1%}")
            m[1].metric("Risk tier", d["risk_tier"])
            m[2].metric("Contact?", "Yes" if d["flag_contact"] else "No")
            m[3].metric("Expected net value", f"{d['expected_net_value']:,.0f}")
            st.write("**What pushed the score up:** " + (d.get("top_risk_factors") or "nothing notable"))
            st.caption("Model associations (SHAP), not proven causes. Numbers in brackets are log-odds contributions.")
            skip = {"split", "churn_probability", "risk_tier", "flag_contact", "customer_value",
                    "expected_net_value", "top_risk_factors"}
            rec = pd.DataFrame({"field": [k for k in d if k not in skip],
                                "value": [str(v) for k, v in d.items() if k not in skip]})
            st.dataframe(rec, hide_index=True, width="stretch")


def page_model(ds: str, info: dict):
    meta, cfg = info.get("model_meta") or {}, info.get("decision_config") or {}
    if not meta:
        st.info("No model metadata was loaded for this dataset.")
        return
    c = st.columns(4)
    c[0].metric("Model", str(meta.get("model_type", "n/a")))
    c[1].metric("Test ROC-AUC", f"{meta['test_roc_auc']:.3f}" if "test_roc_auc" in meta else "n/a")
    c[2].metric("Test PR-AUC", f"{meta['test_pr_auc']:.3f}" if "test_pr_auc" in meta else "n/a")
    cal = meta.get("calibration") or {}
    c[3].metric("Brier score", f"{cal['brier']:.3f}" if cal.get("brier") is not None else "n/a")

    st.subheader("Which columns the model relied on")
    imp = cached("insight_table", ds, table="shap_importance_by_column")
    if not imp.empty:
        imp = imp.head(12)
        st.altair_chart(alt.Chart(imp).mark_bar().encode(
            x=alt.X("mean_abs_shap:Q", title="mean |SHAP| (summed over the column's encoded features)"),
            y=alt.Y("column:N", sort="-x", title=None), tooltip=["column", "mean_abs_shap"]), width="stretch")
    st.caption("SHAP shows what the model used, i.e. associations in the data, not what causes churn.")

    st.subheader("Contact strategies compared (on unseen test customers)")
    strat = cached("insight_table", ds, table="strategy_comparison")
    if not strat.empty:
        st.dataframe(strat, hide_index=True, width="stretch")
    st.write(f"Active strategy: **{cfg.get('strategy', 'n/a')}**, contact threshold "
             f"**{cfg.get('contact_threshold', 'n/a')}**, High-tier threshold **{cfg.get('high_tier_threshold', 'n/a')}**.")
    for note in cfg.get("fallbacks_triggered") or []:
        st.warning(note)

    sens = cached("insight_table", ds, table="threshold_sensitivity")
    if not sens.empty:
        st.subheader("How the threshold moves with the save rate")
        st.caption("The save rate (how often an offer keeps a customer) is unknown until you run a trial.")
        st.dataframe(sens, hide_index=True, width="stretch")
    with st.expander("Business inputs used (placeholders unless changed in the notebook)"):
        st.json(cfg.get("business_inputs", {}))


def page_assistant(ds: str, info: dict):
    st.info("**Coming next.** The assistant will answer in natural language by combining:\n\n"
            "- **SQL** over this dataset (actual numbers, read-only)\n"
            "- **ML predictions and SHAP** (who is at risk and why)\n"
            "- **RAG** over your company's own documents (policies, retention playbooks)\n\n"
            "It will cite which source each statement came from, and it will not invent statistics.")


PAGES = {"Overview": page_overview, "Customer Analytics": page_analytics, "Churn Predictions": page_predictions,
         "Model & Explainability": page_model, "AI Assistant": page_assistant}


# ----------------------------------------------------------------------------- main
def main():
    st.title("📉 Customer Churn Intelligence")
    try:
        datasets = cached("list_datasets")
    except DatabaseConfigError as e:
        st.error(str(e))
        st.markdown("Copy `.env.example` to `.env` and fill in `DATABASE_URL` (local), or add it under "
                    "**Secrets** in Streamlit Community Cloud.")
        st.stop()
    except Exception:
        st.error("Could not reach the database. Check the connection string and that the Neon project is active. "
                 "(Details are hidden to avoid leaking connection information.)")
        st.stop()

    if datasets.empty:
        st.warning("No dataset is loaded yet. Run the Colab notebook, then "
                   "`notebooks/push_to_neon.ipynb` (or `python -m database.loader`).")
        st.stop()

    with st.sidebar:
        ds = st.selectbox("Dataset", datasets["dataset_name"].tolist())
        page = st.radio("Page", list(PAGES))
        if st.button("Refresh data"):
            st.cache_data.clear()
            st.rerun()
        row = datasets[datasets["dataset_name"] == ds].iloc[0]
        st.caption(f"Loaded {pd.to_datetime(row['loaded_at']):%Y-%m-%d %H:%M} UTC")

    info = cached("get_dataset_info", ds)
    st.subheader(page)
    PAGES[page](ds, info)


main()
