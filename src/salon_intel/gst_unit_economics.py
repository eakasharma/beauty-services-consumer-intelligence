"""Service unit economics and CM-PACH under post-Sep 2025 GST (5% without ITC)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from salon_intel.schemas import ServiceCatalogSchema


@dataclass(frozen=True)
class TaxRegimeConfig:
    """Configuration for salon tax regime sensitivity modeling."""

    is_gst_registered: bool = True
    post_sep_2025_no_itc: bool = True
    service_output_gst_rate: float = 0.05


def compute_service_unit_economics(
    catalog_df: pd.DataFrame,
    regime: TaxRegimeConfig = TaxRegimeConfig(),
) -> pd.DataFrame:
    """Calculate pre- vs. post-Sep 2025 unit economics and CM-PACH per SKU.

    Formula:
        CM_i = P_i - C_base_i * (1 + tau_unrecoverable) - (P_i * r_comm_i)
        CM-PACH_i = CM_i / D_i
    """
    df = ServiceCatalogSchema.validate(catalog_df).copy()

    legacy_unrecoverable_tau = 0.0 if regime.is_gst_registered else 1.0
    current_unrecoverable_tau = (
        1.0 if (not regime.is_gst_registered or regime.post_sep_2025_no_itc) else 0.0
    )

    df["commission_inr"] = df["net_price_inr"] * df["stylist_commission_rate"]

    df["consumable_cost_legacy_inr"] = df["consumable_cost_pre_gst_inr"] * (
        1.0 + df["input_gst_rate"] * legacy_unrecoverable_tau
    )
    df["consumable_cost_current_inr"] = df["consumable_cost_pre_gst_inr"] * (
        1.0 + df["input_gst_rate"] * current_unrecoverable_tau
    )

    df["cm_legacy_inr"] = (
        df["net_price_inr"] - df["consumable_cost_legacy_inr"] - df["commission_inr"]
    )
    df["cm_current_inr"] = (
        df["net_price_inr"] - df["consumable_cost_current_inr"] - df["commission_inr"]
    )

    df["cm_legacy_pct"] = (df["cm_legacy_inr"] / df["net_price_inr"]) * 100.0
    df["cm_current_pct"] = (df["cm_current_inr"] / df["net_price_inr"]) * 100.0
    df["itc_loss_margin_drag_pp"] = df["cm_current_pct"] - df["cm_legacy_pct"]

    df["rev_per_chair_hour_inr"] = df["net_price_inr"] / df["duration_hours"]
    df["cm_pach_legacy_inr"] = df["cm_legacy_inr"] / df["duration_hours"]
    df["cm_pach_current_inr"] = df["cm_current_inr"] / df["duration_hours"]

    if regime.is_gst_registered:
        df["customer_bill_legacy_inr"] = df["net_price_inr"] * 1.18
        df["customer_bill_current_inr"] = df["net_price_inr"] * (
            1.0 + regime.service_output_gst_rate
        )
        df["checkout_tax_savings_inr"] = (
            df["customer_bill_legacy_inr"] - df["customer_bill_current_inr"]
        )
    else:
        df["customer_bill_legacy_inr"] = df["net_price_inr"]
        df["customer_bill_current_inr"] = df["net_price_inr"]
        df["checkout_tax_savings_inr"] = 0.0

    return df.sort_values("cm_pach_current_inr", ascending=False).reset_index(drop=True)


def get_illustrative_indian_salon_catalog() -> pd.DataFrame:
    """Return calibrated mid-tier urban Indian salon benchmark catalog."""
    rows = [
        (
            "SRV_001",
            "HD Bridal Makeup Package",
            "Bridal",
            "999722",
            18000.0,
            2400.0,
            0.18,
            0.20,
            4.0,
            True,
        ),
        (
            "SRV_002",
            "Signature Facial / Cleanup",
            "Skin",
            "999722",
            2200.0,
            420.0,
            0.18,
            0.20,
            1.0,
            True,
        ),
        (
            "SRV_003",
            "Full Arms + Legs Waxing (Rica)",
            "Essentials",
            "999722",
            1200.0,
            220.0,
            0.18,
            0.20,
            0.75,
            True,
        ),
        (
            "SRV_004",
            "Global Hair Color / Balayage",
            "Hair",
            "999721",
            4500.0,
            1150.0,
            0.18,
            0.25,
            2.5,
            True,
        ),
        (
            "SRV_005",
            "Keratin / Hair Botox Treatment",
            "Hair",
            "999721",
            5500.0,
            1450.0,
            0.18,
            0.25,
            3.0,
            True,
        ),
        (
            "SRV_006",
            "Women's Haircut & Blowdry",
            "Hair",
            "999721",
            800.0,
            45.0,
            0.18,
            0.25,
            0.75,
            True,
        ),
        (
            "SRV_007",
            "Eyebrow Threading / Upper Lip",
            "Essentials",
            "999722",
            100.0,
            5.0,
            0.18,
            0.15,
            0.20,
            True,
        ),
        (
            "SRV_008",
            "Olaplex / Deep Nourish Hair Spa",
            "Hair",
            "999721",
            1800.0,
            280.0,
            0.18,
            0.20,
            1.0,
            True,
        ),
        (
            "SRV_009",
            "De-Tan / Express Glow Add-on",
            "Skin",
            "999722",
            1350.0,
            210.0,
            0.18,
            0.20,
            0.50,
            True,
        ),
    ]
    cols = [
        "service_id",
        "service_name",
        "category",
        "sac_hsn_code",
        "net_price_inr",
        "consumable_cost_pre_gst_inr",
        "input_gst_rate",
        "stylist_commission_rate",
        "duration_hours",
        "is_service",
    ]
    return pd.DataFrame(rows, columns=cols)
