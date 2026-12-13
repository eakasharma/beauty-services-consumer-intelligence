"""Unit tests for post-pilot chronology, schema integrity, and causal audit gates."""

from pathlib import Path

import pandas as pd

from salon_intel.pilot_evaluation import DEFAULT_DATA_DIR, run_pilot_impact_audit


def test_post_pilot_chronology_and_referential_integrity():
    base_tx = pd.read_parquet(DEFAULT_DATA_DIR / "pos_transactions.parquet")
    pilot_tx = pd.read_parquet(DEFAULT_DATA_DIR / "post_pilot_transactions.parquet")
    rct = pd.read_parquet(DEFAULT_DATA_DIR / "post_pilot_rct_cohort.parquet")

    assert pilot_tx["transaction_ts"].min() >= pd.Timestamp("2026-10-01")
    assert pilot_tx["transaction_ts"].max() < pd.Timestamp("2026-12-10")
    assert base_tx["transaction_ts"].max() < pilot_tx["transaction_ts"].min()

    base_tokens = set(base_tx[base_tx["booking_status"] == "completed"]["client_token"])
    assert set(rct["client_token"]).issubset(base_tokens)
    assert len(rct) == 360
    assert (rct["arm"] == "treatment").sum() == 180
    assert (rct["arm"] == "control").sum() == 180


def test_post_pilot_causal_gates_and_kpi_lifts(tmp_path: Path):
    res = run_pilot_impact_audit(
        DEFAULT_DATA_DIR,
        n_mc=60_000,
        seed=2026,
        output_json=tmp_path / "pilot_audit.json",
    )

    sc = res["scorecard_tier_b_indexed"]
    rct = res["rct_cuped_bayesian_audit"]

    assert 5.0 <= sc["offpeak_utilization_delta_pp"] <= 20.0
    assert sc["first_rebook_cancel_delta_pp"] <= -20.0
    assert 5.0 <= sc["net_cm_lift_pct"] <= 35.0
    assert sc["new_clients_per_day_index_base100"] >= 100.0
    assert sc["csat_pilot"] > sc["csat_baseline"]
    assert sc["digital_acquisition_share_delta_pp"] > 5.0

    assert rct["cuped_variance_reduction_pct"] >= 25.0
    assert rct["passes_pre_registered_ship_gate"] is True
    assert res["panchang_its_visits"]["its_p_value"] < 0.05
    assert res["hinglish_absa_complaint_shift"]["wait_time_scheduling"]["delta_pp"] < 0.0
