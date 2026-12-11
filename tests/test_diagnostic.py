"""Unit tests for schemas, GST CM-PACH calculations, and DuckDB diagnostics."""

from pathlib import Path

import pandera.errors as pa_errors
import pytest

from salon_intel.diagnostic_pipeline import (
    generate_calibrated_synthetic_twin,
    run_business_diagnostic,
)
from salon_intel.gst_unit_economics import (
    TaxRegimeConfig,
    compute_service_unit_economics,
    get_illustrative_indian_salon_catalog,
)
from salon_intel.schemas import ServiceCatalogSchema


def test_post_sep_2025_gst_cm_pach_exact_math():
    """Verify exact CM-PACH and ITC margin drag for benchmark Indian salon services."""
    catalog = get_illustrative_indian_salon_catalog()
    econ = compute_service_unit_economics(
        catalog, regime=TaxRegimeConfig(is_gst_registered=True, post_sep_2025_no_itc=True)
    ).set_index("service_id")

    assert round(econ.loc["SRV_001", "cm_pach_current_inr"], 0) == 2892.0
    assert round(econ.loc["SRV_001", "itc_loss_margin_drag_pp"], 1) == -2.4

    assert round(econ.loc["SRV_005", "cm_pach_current_inr"], 0) == 805.0
    assert round(econ.loc["SRV_005", "itc_loss_margin_drag_pp"], 1) == -4.7

    assert round(econ.loc["SRV_007", "cm_current_pct"], 1) == 79.1
    assert (
        econ.loc["SRV_001", "cm_pach_current_inr"]
        > 7.0 * econ.loc["SRV_007", "cm_pach_current_inr"]
    )


def test_pandera_rejects_invalid_sac_code():
    """Ensure Pandera blocks salon services missing valid Indian SAC codes."""
    bad_catalog = get_illustrative_indian_salon_catalog()
    bad_catalog.loc[0, "sac_hsn_code"] = "999999"
    with pytest.raises(pa_errors.SchemaError):
        ServiceCatalogSchema.validate(bad_catalog)


def test_end_to_end_synthetic_diagnostic_and_redaction(tmp_path: Path):
    """Run complete DuckDB pipeline and verify Tier-B confidential redaction."""
    generate_calibrated_synthetic_twin(tmp_path, seed=7, n_clients=250)
    public_out = run_business_diagnostic(tmp_path, publish_indexed_only=True)

    assert "net_revenue_inr" not in public_out["monthly_trend"].columns
    assert "revenue_index_base100" in public_out["monthly_trend"].columns
    assert not public_out["utilization_heatmap"].empty
    assert set(public_out["retention_pareto"]["client_group"]) == {
        "Repeat Clients (2+ Visits)",
        "One-Time Clients (1 Visit)",
    }
