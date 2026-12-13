"""Post-pilot 70-day operational KPI audit and causal impact evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from salon_intel.absa_hinglish import ASPECTS, HinglishABSAClassifier
from salon_intel.causal_eval import (
    apply_cuped_adjustment,
    evaluate_panchang_controlled_its,
    wilson_ci_95,
)
from salon_intel.forecast_panchang import build_daily_demand_with_panchang
from salon_intel.gst_unit_economics import TaxRegimeConfig, compute_service_unit_economics
from salon_intel.schemas import CapacityScheduleSchema, PosTransactionsSchema

PILOT_START = "2026-10-01"
PILOT_END = "2026-12-09"
DEFAULT_DATA_DIR = Path(os.getenv("SALON_DATA_DIR", "data/synthetic_twin"))


def run_pilot_impact_audit(
    data_dir: Path = DEFAULT_DATA_DIR,
    regime: TaxRegimeConfig | None = None,
    n_mc: int = 100_000,
    seed: int = 2026,
    output_json: Path | None = None,
) -> dict[str, object]:
    """Compute before-and-after indexed KPIs, CUPED/Bayesian lift, ITS, and ABSA shifts."""
    regime = regime or TaxRegimeConfig()
    catalog = compute_service_unit_economics(
        pd.read_parquet(data_dir / "service_catalog.parquet"), regime=regime
    )
    base_tx = PosTransactionsSchema.validate(pd.read_parquet(data_dir / "pos_transactions.parquet"))
    base_cap = CapacityScheduleSchema.validate(
        pd.read_parquet(data_dir / "capacity_schedule.parquet")
    )
    pilot_tx = PosTransactionsSchema.validate(
        pd.read_parquet(data_dir / "post_pilot_transactions.parquet")
    )
    pilot_cap = CapacityScheduleSchema.validate(
        pd.read_parquet(data_dir / "post_pilot_capacity.parquet")
    )
    rct_df = pd.read_parquet(data_dir / "post_pilot_rct_cohort.parquet")
    base_reviews = pd.read_parquet(data_dir / "hinglish_reviews.parquet")
    pilot_reviews = pd.read_parquet(data_dir / "post_pilot_hinglish_reviews.parquet")

    con = duckdb.connect(database=":memory:")
    con.register("cat", catalog)
    con.register("base_tx", base_tx)
    con.register("base_cap", base_cap)
    con.register("pilot_tx", pilot_tx)
    con.register("pilot_cap", pilot_cap)

    def _period_kpis(tx_tbl: str, cap_tbl: str) -> dict[str, float]:
        row = (
            con.execute(
                f"""
                WITH open_days AS (
                    SELECT COUNT(DISTINCT date) AS n_open_days, SUM(active_chairs) AS avail_hrs
                    FROM {cap_tbl}
                    WHERE is_salon_open
                ),
                offpeak_avail AS (
                    SELECT SUM(active_chairs) AS offpeak_avail_hrs
                    FROM {cap_tbl}
                    WHERE is_salon_open
                      AND day_of_week IN ('Monday', 'Wednesday', 'Thursday')
                      AND hour_of_day BETWEEN 11 AND 15
                ),
                comp AS (
                    SELECT
                        t.invoice_id,
                        t.net_billed_inr,
                        t.discount_inr,
                        t.csat_score,
                        t.acquisition_channel,
                        DAYNAME(t.transaction_ts) AS dow,
                        EXTRACT(HOUR FROM t.transaction_ts) AS hr,
                        c.duration_hours,
                        c.consumable_cost_current_inr,
                        c.stylist_commission_rate
                    FROM {tx_tbl} t
                    JOIN cat c ON t.service_id = c.service_id
                    WHERE t.booking_status = 'completed'
                ),
                rebook AS (
                    SELECT
                        100.0 * COUNT(DISTINCT CASE WHEN booking_status != 'completed' THEN invoice_id END)
                        / NULLIF(COUNT(DISTINCT invoice_id), 0) AS first_rebook_cancel_pct
                    FROM {tx_tbl}
                    WHERE rebook_stage = 'first_rebook'
                ),
                acq AS (
                    SELECT
                        100.0 * COUNT(DISTINCT CASE WHEN acquisition_channel IN ('google_maps', 'whatsapp', 'instagram') THEN invoice_id END)
                        / NULLIF(COUNT(DISTINCT invoice_id), 0) AS digital_acq_share_pct,
                        COUNT(DISTINCT invoice_id) AS new_client_visits
                    FROM {tx_tbl}
                    WHERE booking_status = 'completed' AND acquisition_channel != 'repeat'
                )
                SELECT
                    o.n_open_days,
                    COUNT(DISTINCT c.invoice_id) AS completed_visits,
                    SUM(c.net_billed_inr) / o.n_open_days AS rev_per_open_day,
                    SUM(c.net_billed_inr) / NULLIF(COUNT(DISTINCT c.invoice_id), 0) AS atv_inr,
                    SUM(
                        c.net_billed_inr - c.consumable_cost_current_inr - (c.net_billed_inr * c.stylist_commission_rate)
                    ) / o.n_open_days AS cm_per_open_day,
                    100.0 * SUM(c.duration_hours) / o.avail_hrs AS overall_util_pct,
                    100.0 * SUM(
                        CASE WHEN c.dow IN ('Monday', 'Wednesday', 'Thursday') AND c.hr BETWEEN 11 AND 15
                        THEN c.duration_hours ELSE 0 END
                    ) / oa.offpeak_avail_hrs AS offpeak_util_pct,
                    AVG(c.csat_score) AS avg_csat,
                    r.first_rebook_cancel_pct,
                    a.digital_acq_share_pct,
                    a.new_client_visits / o.n_open_days AS new_clients_per_open_day
                FROM comp c, open_days o, offpeak_avail oa, rebook r, acq a
                GROUP BY
                    o.n_open_days, o.avail_hrs, oa.offpeak_avail_hrs,
                    r.first_rebook_cancel_pct, a.digital_acq_share_pct, a.new_client_visits
                """
            )
            .df()
            .iloc[0]
        )
        return {k: float(v) for k, v in row.items()}

    base_kpi = _period_kpis("base_tx", "base_cap")
    pilot_kpi = _period_kpis("pilot_tx", "pilot_cap")

    y_post = rct_df["completed_repeat_60d"].to_numpy(dtype=float)
    x_pre = rct_df["pre_90d_visits"].to_numpy(dtype=float)
    is_t = (rct_df["arm"] == "treatment").to_numpy(dtype=bool)
    cuped = apply_cuped_adjustment(y_post, x_pre, is_t)

    n_c = int((~is_t).sum())
    n_t = int(is_t.sum())
    succ_c = int(y_post[~is_t].sum())
    succ_t = int(y_post[is_t].sum())

    rng = np.random.default_rng(seed)
    draws_c = rng.beta(3.0 + succ_c, 7.0 + (n_c - succ_c), size=n_mc)
    draws_t = rng.beta(3.0 + succ_t, 7.0 + (n_t - succ_t), size=n_mc)
    lift_draws = draws_t - draws_c
    cri_low, cri_high = np.percentile(lift_draws * 100.0, [2.5, 97.5])

    rct_audit = {
        "n_control": n_c,
        "n_treatment": n_t,
        "control_repeat_pct": round(100.0 * succ_c / n_c, 1),
        "treatment_repeat_pct": round(100.0 * succ_t / n_t, 1),
        "raw_lift_pp": round(100.0 * (succ_t / n_t - succ_c / n_c), 1),
        "control_wilson_ci95": list(wilson_ci_95(succ_c, n_c)),
        "treatment_wilson_ci95": list(wilson_ci_95(succ_t, n_t)),
        "raw_p_value": cuped["raw_p_value"],
        "cuped_lift_pp": round(cuped["cuped_lift"] * 100.0, 1),
        "cuped_p_value": cuped["cuped_p_value"],
        "pre_post_correlation_rho": cuped["pre_post_correlation_rho"],
        "cuped_variance_reduction_pct": cuped["variance_reduction_pct"],
        "bayes_prob_t_gt_c_pct": round(float((lift_draws > 0.0).mean() * 100.0), 1),
        "bayes_prob_lift_ge_3pp_pct": round(float((lift_draws >= 0.03).mean() * 100.0), 1),
        "bayes_cri95_pp": [round(float(cri_low), 1), round(float(cri_high), 1)],
        "expected_downside_loss_pp": round(
            float(np.maximum(0.0, draws_c - draws_t).mean() * 100.0), 2
        ),
        "passes_pre_registered_ship_gate": bool(
            (lift_draws > 0.0).mean() >= 0.90
            and np.maximum(0.0, draws_c - draws_t).mean() * 100.0 <= 0.25
        ),
    }

    combined_tx = pd.concat([base_tx, pilot_tx], ignore_index=True)
    daily_combined = build_daily_demand_with_panchang(combined_tx)
    its_visits = evaluate_panchang_controlled_its(
        daily_combined, pilot_start_date=PILOT_START, target_col="completed_visits"
    )
    its_revenue = evaluate_panchang_controlled_its(
        daily_combined, pilot_start_date=PILOT_START, target_col="net_revenue_inr"
    )

    clf = HinglishABSAClassifier()
    base_pred = clf.predict_dataframe(base_reviews[["review_id", "review_text"]])
    pilot_pred = clf.predict_dataframe(pilot_reviews[["review_id", "review_text"]])
    absa_shift = {}
    for asp in ASPECTS:
        pre_neg = round(float((base_pred[asp] == "negative").mean() * 100.0), 1)
        post_neg = round(float((pilot_pred[asp] == "negative").mean() * 100.0), 1)
        absa_shift[asp] = {
            "baseline_negative_pct": pre_neg,
            "pilot_negative_pct": post_neg,
            "delta_pp": round(post_neg - pre_neg, 1),
        }

    whatsapp_cost_per_open_day = (pilot_tx["invoice_id"].nunique() * 2.30) / pilot_kpi[
        "n_open_days"
    ]
    net_pilot_cm_per_day = pilot_kpi["cm_per_open_day"] - whatsapp_cost_per_open_day

    scorecard = {
        "pilot_window": f"{PILOT_START} to {PILOT_END}",
        "pilot_open_days": int(pilot_kpi["n_open_days"]),
        "monthly_revenue_index_base100": round(
            100.0 * pilot_kpi["rev_per_open_day"] / base_kpi["rev_per_open_day"], 1
        ),
        "panchang_its_causal_revenue_lift_pct": its_revenue["relative_causal_lift_pct"],
        "panchang_its_causal_visits_lift_pct": its_visits["relative_causal_lift_pct"],
        "panchang_its_visits_p_value": its_visits["its_p_value"],
        "atv_index_base100": round(100.0 * pilot_kpi["atv_inr"] / base_kpi["atv_inr"], 1),
        "atv_lift_pct": round(100.0 * (pilot_kpi["atv_inr"] / base_kpi["atv_inr"] - 1.0), 1),
        "net_cm_index_base100": round(
            100.0 * net_pilot_cm_per_day / base_kpi["cm_per_open_day"], 1
        ),
        "net_cm_lift_pct": round(
            100.0 * (net_pilot_cm_per_day / base_kpi["cm_per_open_day"] - 1.0), 1
        ),
        "overall_utilization_baseline_pct": round(base_kpi["overall_util_pct"], 1),
        "overall_utilization_pilot_pct": round(pilot_kpi["overall_util_pct"], 1),
        "overall_utilization_delta_pp": round(
            pilot_kpi["overall_util_pct"] - base_kpi["overall_util_pct"], 1
        ),
        "offpeak_utilization_baseline_pct": round(base_kpi["offpeak_util_pct"], 1),
        "offpeak_utilization_pilot_pct": round(pilot_kpi["offpeak_util_pct"], 1),
        "offpeak_utilization_delta_pp": round(
            pilot_kpi["offpeak_util_pct"] - base_kpi["offpeak_util_pct"], 1
        ),
        "first_rebook_cancel_baseline_pct": round(base_kpi["first_rebook_cancel_pct"], 1),
        "first_rebook_cancel_pilot_pct": round(pilot_kpi["first_rebook_cancel_pct"], 1),
        "first_rebook_cancel_delta_pp": round(
            pilot_kpi["first_rebook_cancel_pct"] - base_kpi["first_rebook_cancel_pct"], 1
        ),
        "digital_acquisition_share_baseline_pct": round(base_kpi["digital_acq_share_pct"], 1),
        "digital_acquisition_share_pilot_pct": round(pilot_kpi["digital_acq_share_pct"], 1),
        "digital_acquisition_share_delta_pp": round(
            pilot_kpi["digital_acq_share_pct"] - base_kpi["digital_acq_share_pct"], 1
        ),
        "new_clients_per_day_index_base100": round(
            100.0 * pilot_kpi["new_clients_per_open_day"] / base_kpi["new_clients_per_open_day"],
            1,
        ),
        "csat_baseline": round(base_kpi["avg_csat"], 2),
        "csat_pilot": round(pilot_kpi["avg_csat"], 2),
        "csat_delta": round(pilot_kpi["avg_csat"] - base_kpi["avg_csat"], 2),
    }

    summary = {
        "scorecard_tier_b_indexed": scorecard,
        "rct_cuped_bayesian_audit": rct_audit,
        "panchang_its_visits": its_visits,
        "panchang_its_revenue_relative_pct": its_revenue["relative_causal_lift_pct"],
        "panchang_its_revenue_p_value": its_revenue["its_p_value"],
        "hinglish_absa_complaint_shift": absa_shift,
    }

    target_json = (
        output_json if output_json is not None else (data_dir / "pilot_outcomes_audit.json")
    )
    target_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_pilot_impact_audit(DEFAULT_DATA_DIR)
    print(json.dumps(result, indent=2))
