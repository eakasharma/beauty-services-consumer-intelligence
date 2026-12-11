"""Operating leverage bridge, off-peak mixed bundling, and RICE scoring."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SalonFinancialBaseline:
    """Calibrated 4-chair urban Indian salon operating baseline (post-Sep 2025 GST)."""

    chairs: int = 4
    hours_per_day: float = 9.0
    open_days_per_year: int = 300
    monthly_rent_pre_gst_inr: float = 90000.0
    rent_gst_unrecoverable_rate: float = 0.18
    annual_base_payroll_inr: float = 1440000.0
    annual_utilities_overhead_inr: float = 540000.0
    baseline_utilization: float = 0.49
    baseline_rev_per_booked_hr_inr: float = 1250.0
    baseline_cm_rate: float = 0.56

    @property
    def available_chair_hours_year(self) -> float:
        return self.chairs * self.hours_per_day * self.open_days_per_year

    @property
    def annual_fixed_costs_inr(self) -> float:
        annual_rent_gross = (
            self.monthly_rent_pre_gst_inr * (1.0 + self.rent_gst_unrecoverable_rate) * 12.0
        )
        return annual_rent_gross + self.annual_base_payroll_inr + self.annual_utilities_overhead_inr


def evaluate_leverage_scenario(
    name: str,
    baseline: SalonFinancialBaseline,
    utilization: float,
    rev_per_booked_hr_inr: float,
    cm_rate: float,
) -> dict[str, float | str]:
    """Compute annual revenue, RevPACH, CM-PACH, EBITDA (INR Lakh), and operating margin."""
    avail_hrs = baseline.available_chair_hours_year
    booked_hrs = avail_hrs * utilization
    annual_rev = booked_hrs * rev_per_booked_hr_inr
    annual_cm = annual_rev * cm_rate
    fixed_costs = baseline.annual_fixed_costs_inr
    ebitda = annual_cm - fixed_costs

    return {
        "scenario": name,
        "utilization_pct": round(utilization * 100.0, 1),
        "cm_pct": round(cm_rate * 100.0, 1),
        "rev_per_booked_hr_inr": round(rev_per_booked_hr_inr, 1),
        "rev_pach_inr": round(annual_rev / avail_hrs, 0),
        "cm_pach_inr": round(annual_cm / avail_hrs, 0),
        "annual_revenue_lakh": round(annual_rev / 1e5, 2),
        "annual_ebitda_lakh": round(ebitda / 1e5, 2),
        "ebitda_margin_pct": round((ebitda / max(annual_rev, 1.0)) * 100.0, 1),
    }


def build_operating_leverage_bridge(
    baseline: SalonFinancialBaseline = SalonFinancialBaseline(),
) -> pd.DataFrame:
    """Build the 5-stage Utilization-First Operating Leverage Bridge."""
    stages = [
        ("Baseline (49% Util, 56% CM)", 0.49, 1250.0, 0.56),
        ("+ Lever 1: Off-Peak Util to 58% (+9 pp)", 0.58, 1250.0, 0.56),
        ("+ Lever 2: Mix Shift & Add-ons (+10% Rev/hr)", 0.58, 1375.0, 0.56),
        ("+ Lever 3: Backbar & Pricing (+2 pp CM)", 0.58, 1375.0, 0.58),
        ("Top-Quartile Target (63% Util, 58% CM)", 0.63, 1425.0, 0.58),
    ]
    rows = [evaluate_leverage_scenario(name, baseline, u, r, cm) for name, u, r, cm in stages]
    df = pd.DataFrame(rows)
    base_ebitda = float(df.loc[0, "annual_ebitda_lakh"])
    df["incremental_ebitda_lakh"] = df["annual_ebitda_lakh"].diff().fillna(0.0).round(2)
    df["ebitda_multiple_vs_base"] = (df["annual_ebitda_lakh"] / max(base_ebitda, 0.01)).round(2)
    return df


def evaluate_guiltinan_mixed_bundle(
    bundle_name: str,
    standalone_a_price: float,
    standalone_b_price: float,
    bundle_discount_pct: float,
    post_gst_cm_a_inr: float,
    post_gst_cm_b_inr: float,
    combined_duration_hrs: float,
    expected_cannibalization_rate: float = 0.15,
) -> dict[str, float | str | bool]:
    """Evaluate Guiltinan (1987) off-peak mixed bundle profitability net of cannibalization."""
    sum_standalone = standalone_a_price + standalone_b_price
    bundle_price = round(sum_standalone * (1.0 - bundle_discount_pct), 2)
    discount_inr = sum_standalone - bundle_price

    bundle_cm = (post_gst_cm_a_inr + post_gst_cm_b_inr) - discount_inr
    bundle_cm_pach = bundle_cm / combined_duration_hrs

    net_incremental_cm_per_sale = (1.0 - expected_cannibalization_rate) * (
        bundle_cm - post_gst_cm_a_inr
    ) - expected_cannibalization_rate * discount_inr

    return {
        "bundle_name": bundle_name,
        "standalone_total_inr": sum_standalone,
        "bundle_price_inr": bundle_price,
        "bundle_discount_pct": round(bundle_discount_pct * 100.0, 1),
        "bundle_post_gst_cm_inr": round(bundle_cm, 2),
        "bundle_cm_pach_inr_hr": round(bundle_cm_pach, 0),
        "net_incremental_cm_after_cannib_inr": round(net_incremental_cm_per_sale, 2),
        "is_accretive_off_peak": bool(net_incremental_cm_per_sale > 0 and bundle_cm_pach >= 650.0),
    }


def build_rice_prioritization_matrix() -> pd.DataFrame:
    """Rank all 6 Phase-3 growth initiatives via RICE (Reach x Impact x Confidence / Effort)."""
    initiatives = [
        (
            "INIT_01",
            "Checkout Rebook + WhatsApp 48h/24h Anti-Inflation SOP",
            85,
            3.0,
            0.90,
            1.5,
            "Days 1-30 (Pilot Core)",
        ),
        (
            "INIT_02",
            "Tue-Thu Off-Peak Guiltinan Mixed Bundles (Color+Spa, Facial+DeTan)",
            65,
            3.0,
            0.85,
            2.0,
            "Days 1-30 (Pilot Core)",
        ),
        (
            "INIT_03",
            "GBP Optimization + Reserve with Google + Muhurat Landing Page",
            75,
            2.5,
            0.85,
            2.5,
            "Days 15-45 (Acquisition)",
        ),
        (
            "INIT_04",
            "Quarterly Prepaid Care Memberships (Skin/Hair Credits)",
            45,
            3.0,
            0.80,
            2.5,
            "Days 31-60 (Retention)",
        ),
        (
            "INIT_05",
            "Post-GST Gram-Scale Backbar Dosing & Selective +3-5% Chemical Repricing",
            55,
            2.5,
            0.80,
            2.5,
            "Days 31-60 (Margin)",
        ),
        (
            "INIT_06",
            "Stylist Incentive Realignment (CM-PACH + Completed Rebooks)",
            40,
            2.5,
            0.75,
            3.0,
            "Days 61-90 (Scale)",
        ),
    ]
    rows = []
    for iid, name, reach, impact, conf, effort, phase in initiatives:
        rice = round((reach * impact * conf) / effort, 1)
        rows.append(
            {
                "initiative_id": iid,
                "initiative": name,
                "reach_score": reach,
                "impact_3pt": impact,
                "confidence": conf,
                "effort_wks": effort,
                "rice_score": rice,
                "rollout_window": phase,
            }
        )
    return pd.DataFrame(rows).sort_values("rice_score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print("=== UTILIZATION-FIRST OPERATING LEVERAGE BRIDGE ===")
    print(build_operating_leverage_bridge().to_string(index=False))

    print("\n=== GUILTINAN (1987) OFF-PEAK MIXED BUNDLES ===")
    bundles = pd.DataFrame(
        [
            evaluate_guiltinan_mixed_bundle(
                "Global Hair Color + Olaplex Hair Spa (Tue-Thu Off-Peak)",
                4500.0,
                1800.0,
                0.10,
                2018.0,
                1109.6,
                3.5,
                0.15,
            ),
            evaluate_guiltinan_mixed_bundle(
                "Signature Facial + De-Tan Express Glow (Tue-Thu Off-Peak)",
                2200.0,
                1350.0,
                0.10,
                1264.4,
                832.2,
                1.5,
                0.15,
            ),
        ]
    )
    print(bundles.to_string(index=False))

    print("\n=== RICE INITIATIVE PRIORITIZATION MATRIX ===")
    print(build_rice_prioritization_matrix().to_string(index=False))
