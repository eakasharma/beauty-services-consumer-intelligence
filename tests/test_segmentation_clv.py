"""Unit tests for BG/NBD CLV intervals, clustering stability, and margin floors."""

from pathlib import Path

from salon_intel.diagnostic_pipeline import generate_calibrated_synthetic_twin
from salon_intel.segmentation_clv import run_customer_segmentation_pipeline


def test_bayesian_clv_and_credible_intervals(tmp_path: Path):
    """Verify BG/NBD + Gamma-Gamma outputs valid probabilities and ordered 95% credible intervals."""
    generate_calibrated_synthetic_twin(tmp_path, seed=19, n_clients=300)
    res = run_customer_segmentation_pipeline(tmp_path, holdout_days=90, n_bootstrap_ari=30, seed=19)

    scores = res["client_scores"]
    assert (scores["p_alive"].between(0.0, 1.0)).all()
    assert (scores["clv_12m_ci95_low_inr"] <= scores["clv_12m_ci95_high_inr"]).all()
    assert res["holdout_validation"]["actual_holdout_visits"] > 0
    assert res["holdout_validation"]["predicted_holdout_visits"] > 0


def test_bootstrap_ari_and_post_gst_discount_guardrails(tmp_path: Path):
    """Verify cluster stability reporting and positive post-offer GST contribution floor."""
    generate_calibrated_synthetic_twin(tmp_path, seed=23, n_clients=320)
    res = run_customer_segmentation_pipeline(tmp_path, holdout_days=90, n_bootstrap_ari=40, seed=23)

    assert res["stability_report"]["bootstrap_ari_mean"] > 0.45
    summary = res["persona_summary"]
    assert len(summary) >= 4
    assert (summary["post_offer_cm_floor_pct"] >= 30.0).all()
