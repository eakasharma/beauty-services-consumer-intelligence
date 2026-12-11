"""Unit tests for Cochran FPC, pricing curves, and Hinglish ABSA."""

from pathlib import Path

from salon_intel.absa_hinglish import (
    HinglishABSAClassifier,
    audit_absa_reliability,
    generate_synthetic_hinglish_reviews,
)
from salon_intel.pricing_research import (
    analyze_van_westendorp_nms,
    calculate_cochran_fpc,
    evaluate_gabor_granger_ladder,
    generate_synthetic_pricing_survey,
)


def test_cochran_fpc_exact_table_verification():
    """Verify Cochran FPC math matches exact SMB survey sizing bounds."""
    plan_500_5 = calculate_cochran_fpc(population_n=500, margin_of_error=0.05)
    assert plan_500_5.required_valid_completes == 218
    assert plan_500_5.gross_completes_after_discard == 243
    assert plan_500_5.invites_required == 810
    assert plan_500_5.requires_in_salon_capture is True

    plan_500_7 = calculate_cochran_fpc(population_n=500, margin_of_error=0.07)
    assert plan_500_7.required_valid_completes == 142
    assert plan_500_7.gross_completes_after_discard == 158
    assert plan_500_7.invites_required == 527


def test_van_westendorp_nms_and_bias_calibration(tmp_path: Path):
    """Verify monotonicity discard, PSM bounds, and 1/1.21 vs 1/1.28 calibration."""
    df = generate_synthetic_pricing_survey(tmp_path / "survey.parquet", n_respondents=160, seed=11)

    facial = analyze_van_westendorp_nms(df, service_id="SRV_002", n_bootstrap=80)
    assert facial["pmc_inr"] < facial["opp_raw_inr"] < facial["pme_inr"]
    assert facial["bias_calibration_divisor"] == 1.21
    assert facial["calibrated_opp_inr"] < facial["opp_raw_inr"]

    keratin = analyze_van_westendorp_nms(df, service_id="SRV_005", n_bootstrap=80)
    assert keratin["bias_calibration_divisor"] == 1.28
    assert keratin["discard_rate_pct"] > 0.0


def test_gabor_granger_post_gst_margin_curve():
    """Verify Gabor-Granger calculates calibrated demand & negative price elasticity."""
    ladder = evaluate_gabor_granger_ladder(
        price_points_inr=[4000.0, 4500.0, 5000.0],
        stated_buy_rates=[0.80, 0.68, 0.48],
        consumable_cost_post_gst_inr=1357.0,
        stylist_commission_rate=0.25,
        is_specialty=True,
    )
    assert (ladder["calibrated_buy_pct"] < ladder["stated_buy_pct"]).all()
    assert ladder["arc_price_elasticity"].dropna().lt(0).all()


def test_hinglish_absa_multi_aspect_and_kappa_gate():
    """Verify Hinglish clause sentiment separation and Cohen's kappa >= 0.70 gate."""
    clf = HinglishABSAClassifier()
    rec = clf.predict_one("TEST_1", "Hair spa bahut accha tha but waiting time thoda zyada laga.")
    assert rec.detected_code_mix is True
    assert rec.service_quality == "positive"
    assert rec.wait_time_scheduling == "negative"

    gold_df = generate_synthetic_hinglish_reviews(n_reviews=120, seed=99)
    pred_df = clf.predict_dataframe(gold_df[["review_id", "review_text"]])
    audit = audit_absa_reliability(gold_df, pred_df, kappa_gate=0.70)
    assert audit["passes_gate"].all()
