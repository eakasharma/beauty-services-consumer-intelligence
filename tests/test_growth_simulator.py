"""Unit tests for EBITDA leverage bridge, mixed bundles, and RICE ranking."""

from salon_intel.growth_simulator import (
    SalonFinancialBaseline,
    build_operating_leverage_bridge,
    build_rice_prioritization_matrix,
    evaluate_guiltinan_mixed_bundle,
)


def test_operating_leverage_bridge_exact_ebitda_expansion():
    """Verify Utilization-First sequencing reproduces 3.9x-5.3x EBITDA bridge accurately."""
    bridge = build_operating_leverage_bridge(SalonFinancialBaseline())

    assert bridge.loc[0, "annual_ebitda_lakh"] == 4.50
    assert bridge.loc[1, "annual_ebitda_lakh"] == 11.30
    assert bridge.loc[2, "annual_ebitda_lakh"] == 15.69
    assert bridge.loc[3, "annual_ebitda_lakh"] == 17.41
    assert bridge.loc[4, "annual_ebitda_lakh"] == 23.69
    assert bridge.loc[3, "ebitda_multiple_vs_base"] >= 3.85
    assert bridge.loc[4, "ebitda_multiple_vs_base"] >= 5.25


def test_guiltinan_mixed_bundles_accretive_off_peak():
    """Verify hero bundles remain strongly margin-accretive after 10% discount & 15% cannibalization."""
    b1 = evaluate_guiltinan_mixed_bundle(
        "Color + Olaplex", 4500.0, 1800.0, 0.10, 2018.0, 1109.6, 3.5, 0.15
    )
    b2 = evaluate_guiltinan_mixed_bundle(
        "Facial + De-Tan", 2200.0, 1350.0, 0.10, 1264.4, 832.2, 1.5, 0.15
    )
    assert b1["is_accretive_off_peak"] is True
    assert b2["is_accretive_off_peak"] is True
    assert b1["net_incremental_cm_after_cannib_inr"] > 300.0
    assert b2["net_incremental_cm_after_cannib_inr"] > 300.0


def test_rice_prioritization_ranks_whatsapp_and_bundles_first():
    """Verify zero-CAPEX retention & off-peak utilization levers top the RICE roadmap."""
    rice = build_rice_prioritization_matrix()
    assert rice.loc[0, "initiative_id"] == "INIT_01"
    assert rice.loc[1, "initiative_id"] == "INIT_02"
    assert (rice["rice_score"].diff().dropna() <= 0).all()
