"""Unit tests for power bounds, CUPED, ITS lift recovery, and DCR checks."""

from pathlib import Path

import numpy as np
import pandas as pd

from salon_intel.causal_eval import (
    compute_two_proportion_power_and_n,
    evaluate_panchang_controlled_its,
    evaluate_power_vs_bayesian_matrix,
    simulate_cuped_retention_pilot,
)
from salon_intel.diagnostic_pipeline import generate_calibrated_synthetic_twin
from salon_intel.forecast_panchang import build_daily_demand_with_panchang
from salon_intel.privacy_audit import audit_synthetic_privacy_and_fidelity


def test_smb_statistical_power_trap_and_bayesian_certainty():
    """Verify frequentist sample requirement (~1,098-1,100) and Bayesian decision certainty."""
    power_req = compute_two_proportion_power_and_n(p0=0.30, p1=0.38)
    assert 1098 <= power_req["total_n_80pct_power"] <= 1100
    assert power_req["cohens_h"] == 0.1692

    mat = evaluate_power_vs_bayesian_matrix(arm_sizes=[100, 150, 200, 500], n_mc=60_000, seed=42)
    row_100 = mat[mat["n_per_arm"] == 100].iloc[0]
    row_200 = mat[mat["n_per_arm"] == 200].iloc[0]

    assert 21.0 <= row_100["freq_power_pct"] <= 23.5
    assert abs(row_100["freq_p_value"] - 0.2324) < 0.005
    assert row_200["bayes_prob_t_gt_c_pct"] >= 94.0
    assert row_200["expected_loss_pp"] <= 0.15


def test_cuped_reduces_variance_substantially():
    """Verify CUPED cuts variance and narrows standard error on SMB retention holdouts."""
    res = simulate_cuped_retention_pilot(n_per_arm=180, seed=42)
    assert res["variance_reduction_pct"] >= 30.0
    assert res["cuped_se"] < res["raw_se"]
    assert res["cuped_se"] / res["raw_se"] <= 0.85
    assert res["cuped_p_value"] < 0.05


def test_panchang_controlled_its_recovers_injected_causal_lift(tmp_path: Path):
    """Verify Panchang-controlled ITS detects an injected +25% post-pilot visit lift."""
    generate_calibrated_synthetic_twin(tmp_path, seed=42, n_clients=500)
    tx = pd.read_parquet(tmp_path / "pos_transactions.parquet")
    daily = build_daily_demand_with_panchang(tx)

    pilot_start = "2026-08-01"
    mask = (daily["date"] >= pd.Timestamp(pilot_start)) & (daily["is_weekly_off"] == 0.0)
    daily.loc[mask, "completed_visits"] = daily.loc[mask, "completed_visits"] + 2.5

    its = evaluate_panchang_controlled_its(daily, pilot_start_date=pilot_start)
    assert its["avg_daily_causal_lift"] >= 1.5
    assert its["its_p_value"] < 0.05


def test_dpdp_privacy_and_fidelity_audit_gate(tmp_path: Path):
    """Verify Wasserstein, Jensen-Shannon, and DCR metrics pass privacy & fidelity gates."""
    d1, d2 = tmp_path / "ref", tmp_path / "syn"
    generate_calibrated_synthetic_twin(d1, seed=11, n_clients=300)
    generate_calibrated_synthetic_twin(d2, seed=29, n_clients=300)
    r_df = pd.read_parquet(d1 / "pos_transactions.parquet")
    s_df = pd.read_parquet(d2 / "pos_transactions.parquet")

    rng = np.random.default_rng(7)
    s_comp = s_df[s_df["booking_status"] == "completed"].copy()
    s_comp["net_billed_inr"] = s_comp["net_billed_inr"] + rng.normal(0.0, 12.0, size=len(s_comp))
    r_comp = r_df[r_df["booking_status"] == "completed"].copy()

    rep = audit_synthetic_privacy_and_fidelity(
        reference_df=r_comp,
        synthetic_df=s_comp,
        numeric_cols=["net_billed_inr", "discount_inr"],
        categorical_cols=["rebook_stage", "acquisition_channel", "payment_mode"],
        output_json=tmp_path / "audit.json",
    )
    assert rep["passes_fidelity_gate"] is True
    assert rep["dcr_privacy_audit"]["passes_privacy_gate"] is True
