"""Unit tests for catchment validation, price parity, and moat scoring."""

from pathlib import Path

import pandera.errors as pa_errors
import pytest

from salon_intel.competitor_intel import (
    CompetitorProfileSchema,
    generate_synthetic_competitor_audit,
    run_competitor_analysis,
)


def test_catchment_radius_pandera_guardrail(tmp_path: Path):
    """Ensure Pandera rejects brick-and-mortar peers outside the 3.0 km hyperlocal radius."""
    profiles, _ = generate_synthetic_competitor_audit(tmp_path)
    bad = profiles.copy()
    bad.loc[bad["competitor_id"] == "COMP_001", "distance_km"] = 3.4
    with pytest.raises(pa_errors.SchemaError):
        CompetitorProfileSchema.validate(bad)


def test_price_parity_and_tier_ordering(tmp_path: Path):
    """Verify Client Salon = 100.0 baseline and Chains > Client > At-Home Apps pricing."""
    generate_synthetic_competitor_audit(tmp_path)
    out = run_competitor_analysis(tmp_path)
    parity = out["price_parity_matrix"].set_index("competitor_id")

    assert parity.loc["COMP_000", "overall_price_parity_index"] == 100.0
    chain_avg = parity[parity["tier"] == "Tier1_Organized_Chain"][
        "overall_price_parity_index"
    ].mean()
    app_avg = parity[parity["tier"] == "Tier2_AtHome_App"]["overall_price_parity_index"].mean()
    assert chain_avg > 115.0
    assert app_avg < 90.0


def test_athome_moat_protects_high_cm_pach_services(tmp_path: Path):
    """Verify chemical hair & bridal show strong physical moats while waxing/threading show high risk."""
    generate_synthetic_competitor_audit(tmp_path)
    moat = run_competitor_analysis(tmp_path)["athome_moat_scorecard"].set_index("service_id")

    assert moat.loc["SRV_001", "substitution_risk"] == "Low (Strong Physical Moat)"
    assert moat.loc["SRV_004", "substitution_risk"] == "Low (Strong Physical Moat)"
    assert moat.loc["SRV_003", "substitution_risk"] == "High (At-Home Commodity Risk)"
    assert moat.loc["SRV_007", "substitution_risk"] == "High (At-Home Commodity Risk)"
