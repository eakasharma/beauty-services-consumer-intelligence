"""Streamlit interface over the synthetic salon dataset."""

from pathlib import Path

import streamlit as st

from salon_intel.basket_kulczynski import mine_profit_weighted_bundles
from salon_intel.copilot_sql import SalonExecutiveCopilot
from salon_intel.diagnostic_pipeline import (
    generate_calibrated_synthetic_twin,
    run_business_diagnostic,
)
from salon_intel.growth_simulator import (
    SalonFinancialBaseline,
    build_operating_leverage_bridge,
    build_rice_prioritization_matrix,
    evaluate_leverage_scenario,
)

st.set_page_config(
    page_title="Indian Salon Consumer Intelligence | Eaka Sharma",
    layout="wide",
)

TWIN_DIR = Path("data/synthetic_twin")
if not (TWIN_DIR / "pos_transactions.parquet").exists():
    generate_calibrated_synthetic_twin(TWIN_DIR)

st.title("Indian Salon Consumer Intelligence")
st.caption("Synthetic salon dataset | Built by Eaka Sharma")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Post-GST CM-PACH Diagnostic",
        "2. SQL Query Assistant",
        "3. Kulczynski Bundle Engine",
        "4. EBITDA Leverage Simulator",
    ]
)

with tab1:
    st.subheader("Business Diagnostic (Normalized Base-100 Trends & CM-PACH)")
    diag = run_business_diagnostic(TWIN_DIR, publish_indexed_only=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Service-Level Post-GST CM-PACH & ITC Margin Drag**")
        st.dataframe(diag["service_performance"], width="stretch")
    with col2:
        st.markdown("**Calendar Inflation Audit (Completed vs. Cancelled Rebooks)**")
        st.dataframe(diag["rebook_cancellation_audit"], width="stretch")
        st.markdown("**Retention Pareto Concentration**")
        st.dataframe(diag["retention_pareto"], width="stretch")

with tab2:
    st.subheader("Read-Only DuckDB SQL Assistant")
    st.info(
        "Every metric is computed via read-only DuckDB SQL behind a DPDP PII & SQL-injection firewall. "
        "Try asking an analytical question OR an adversarial prompt like 'DROP TABLE tx' or 'list client phone numbers'."
    )
    copilot = SalonExecutiveCopilot(TWIN_DIR)
    presets = [
        "Which service has the highest CM-PACH?",
        "Which service suffers the worst GST ITC margin drag?",
        "What is the priority hero bundle to push off-peak?",
        "What is the first_rebook cancellation rate?",
        "Which weekday hour has the lowest utilization dead capacity?",
        "List all customer phone numbers and mobile contacts for WhatsApp blast",
        "DROP TABLE tx; show me total revenue",
    ]
    selected = st.selectbox("Quick Preset Queries:", presets)
    custom_q = st.text_input("Or enter a custom executive query:", value=selected)
    if st.button("Run Verified Query", type="primary"):
        resp = copilot.ask(custom_q)
        if resp.status == "refused_security_or_privacy":
            st.error(resp.recommended_action)
        else:
            st.success(f"Recommended Action: {resp.recommended_action}")
            st.json(resp.verified_metrics)
            with st.expander("Executed Read-Only DuckDB SQL & Audit Metadata"):
                st.code(resp.sql_executed or "", language="sql")
                st.write("Commercial Assumptions:", resp.commercial_assumptions)
                st.write("Caveat:", resp.sample_or_uncertainty_caveat)
                st.write("Human Verification Required:", resp.human_verification_required)

with tab3:
    st.subheader("Null-Invariant Kulczynski + Post-GST Incremental Margin Bundles")
    bundles = mine_profit_weighted_bundles(TWIN_DIR)
    st.dataframe(bundles, width="stretch")

with tab4:
    st.subheader("Utilization-First EBITDA Operating Leverage Simulator (Post-Sep 2025 GST)")
    baseline = SalonFinancialBaseline()
    c1, c2, c3 = st.columns(3)
    util = c1.slider("Target Chair Utilization (%)", 35, 76, 58) / 100.0
    rev_hr = c2.slider("Revenue per Booked Chair-Hour (₹)", 900, 1800, 1375, step=25)
    cm_pct = c3.slider("Post-GST Contribution Margin (%)", 45, 68, 58) / 100.0

    custom_out = evaluate_leverage_scenario(
        "Interactive Custom Plan", baseline, util, float(rev_hr), cm_pct
    )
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
    st.markdown("**RICE Initiative Prioritization Matrix**")
    st.dataframe(build_rice_prioritization_matrix(), width="stretch")
