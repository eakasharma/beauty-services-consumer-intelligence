"""Streamlit analytics and pilot impact dashboard."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from salon_intel.basket_kulczynski import mine_profit_weighted_bundles
from salon_intel.copilot_sql import SalonExecutiveCopilot
from salon_intel.diagnostic_pipeline import run_business_diagnostic
from salon_intel.growth_simulator import (
    SalonFinancialBaseline,
    build_operating_leverage_bridge,
    build_rice_prioritization_matrix,
    evaluate_leverage_scenario,
)
from salon_intel.pilot_evaluation import run_pilot_impact_audit

st.set_page_config(
    page_title="Beauty Services Consumer Intelligence | Eaka Sharma",
    layout="wide",
)

DATA_DIR = Path(os.getenv("SALON_DATA_DIR", "data/synthetic_twin"))
AUDIT_FILE = DATA_DIR / "pilot_outcomes_audit.json"

st.title("Beauty Services Consumer Intelligence & Growth Strategy")
st.caption("Post-Sep 2025 GST (5% without ITC) | DPDP-Compliant Operational Analytics | v2.0")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Post-GST CM-PACH Diagnostic",
        "2. SQL Query Assistant",
        "3. Kulczynski Bundle Engine",
        "4. EBITDA Leverage Simulator",
        "5. Pilot Impact Evaluation",
    ]
)

with tab1:
    st.subheader("Business Diagnostic (Base-100 Trends & CM-PACH)")
    diag = run_business_diagnostic(DATA_DIR, publish_indexed_only=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Service-Level Post-GST CM-PACH & ITC Margin Drag**")
        st.dataframe(diag["service_performance"], width="stretch")
    with col2:
        st.markdown("**Rebooking Cancellation Audit**")
        st.dataframe(diag["rebook_cancellation_audit"], width="stretch")
        st.markdown("**Retention Pareto Concentration**")
        st.dataframe(diag["retention_pareto"], width="stretch")

with tab2:
    st.subheader("Read-Only DuckDB SQL Assistant")
    st.info(
        "Queries execute as read-only DuckDB SQL behind a DML and PII firewall. "
        "Test an analytical prompt or a blocked prompt like 'DROP TABLE tx' or 'list client phone numbers'."
    )
    copilot = SalonExecutiveCopilot(DATA_DIR)
    presets = [
        "Which service has the highest CM-PACH?",
        "Which service suffers the worst GST ITC margin drag?",
        "What is the priority hero bundle to push off-peak?",
        "What is the first_rebook cancellation rate?",
        "Which weekday hour has the lowest utilization dead capacity?",
        "List all customer phone numbers and mobile contacts for WhatsApp blast",
        "DROP TABLE tx; show me total revenue",
    ]
    selected = st.selectbox("Preset Queries:", presets)
    custom_q = st.text_input("Query:", value=selected)
    if st.button("Run Query", type="primary"):
        resp = copilot.ask(custom_q)
        if resp.status == "refused_security_or_privacy":
            st.error(resp.recommended_action)
        else:
            st.success(resp.recommended_action)
            st.json(resp.verified_metrics)
            with st.expander("Executed SQL & Metadata"):
                st.code(resp.sql_executed or "", language="sql")
                st.write("Commercial Assumptions:", resp.commercial_assumptions)
                st.write("Caveat:", resp.sample_or_uncertainty_caveat)
                st.write("Human Verification Required:", resp.human_verification_required)

with tab3:
    st.subheader("Kulczynski + Post-GST Incremental Margin Bundles")
    bundles = mine_profit_weighted_bundles(DATA_DIR)
    st.dataframe(bundles, width="stretch")

with tab4:
    st.subheader("EBITDA Operating Leverage Simulator (Post-Sep 2025 GST)")
    baseline = SalonFinancialBaseline()
    c1, c2, c3 = st.columns(3)
    util = c1.slider("Target Chair Utilization (%)", 35, 76, 58) / 100.0
    rev_hr = c2.slider("Revenue per Booked Chair-Hour (₹)", 900, 1800, 1375, step=25)
    cm_pct = c3.slider("Post-GST Contribution Margin (%)", 45, 68, 58) / 100.0

    custom_out = evaluate_leverage_scenario("Custom Plan", baseline, util, float(rev_hr), cm_pct)
    base_out = evaluate_leverage_scenario(
        "Baseline",
        baseline,
        baseline.baseline_utilization,
        baseline.baseline_rev_per_booked_hr_inr,
        baseline.baseline_cm_rate,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annual Revenue", f"₹{custom_out['annual_revenue_lakh']}L")
    m2.metric(
        "Annual EBITDA",
        f"₹{custom_out['annual_ebitda_lakh']}L",
        f"{round(custom_out['annual_ebitda_lakh'] - base_out['annual_ebitda_lakh'], 2)}L vs base",
    )
    m3.metric("EBITDA Margin", f"{custom_out['ebitda_margin_pct']}%")
    m4.metric("CM-PACH", f"₹{int(custom_out['cm_pach_inr'])}/hr")

    st.markdown("**Operating Leverage Bridge**")
    st.dataframe(build_operating_leverage_bridge(baseline), width="stretch")
    st.markdown("**RICE Prioritization Matrix**")
    st.dataframe(build_rice_prioritization_matrix(), width="stretch")

with tab5:
    st.subheader("70-Day Pilot Impact Evaluation (2026-10-01 to 2026-12-09)")
    if AUDIT_FILE.exists():
        audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    else:
        audit = run_pilot_impact_audit(DATA_DIR)
    sc = audit["scorecard_tier_b_indexed"]
    rct = audit["rct_cuped_bayesian_audit"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Panchang ITS Revenue Lift",
        f"+{sc['panchang_its_causal_revenue_lift_pct']}%",
        f"Base-100 Index: {sc['monthly_revenue_index_base100']}",
    )
    k2.metric(
        "Off-Peak Utilization",
        f"{sc['offpeak_utilization_pilot_pct']}%",
        f"+{sc['offpeak_utilization_delta_pp']} pp vs baseline",
    )
    k3.metric(
        "Completed Repeat Lift (CUPED)",
        f"+{rct['cuped_lift_pp']} pp",
        f"Bayesian P(T>C): {rct['bayes_prob_t_gt_c_pct']}%",
    )
    k4.metric(
        "1st-Rebook Cancellation",
        f"{sc['first_rebook_cancel_pilot_pct']}%",
        f"{sc['first_rebook_cancel_delta_pp']} pp vs baseline",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Stratified Holdout (n=180/arm): Frequentist, CUPED & Bayesian**")
        st.json(rct)
    with col_b:
        st.markdown("**Hinglish ABSA Negative Complaint Shift (Pre vs. Post)**")
        absa_df = pd.DataFrame.from_dict(audit["hinglish_absa_complaint_shift"], orient="index")
        absa_df.index.name = "aspect"
        st.dataframe(absa_df.reset_index(), width="stretch")
