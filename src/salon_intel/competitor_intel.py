"""Hyperlocal competitor price parity, GBP trust velocity, and moat scoring."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from salon_intel.gst_unit_economics import (
    TaxRegimeConfig,
    compute_service_unit_economics,
    get_illustrative_indian_salon_catalog,
)

VALID_TIERS = [
    "Client",
    "Tier1_Organized_Chain",
    "Tier2_AtHome_App",
    "Tier3_Local_Peer",
]


class CompetitorProfileSchema(pa.DataFrameModel):
    """Schema contract for 2-3 km hyperlocal catchment competitors."""

    competitor_id: Series[str] = pa.Field(unique=True, str_matches=r"^COMP_\d{3}$")
    public_alias: Series[str] = pa.Field(unique=True, nullable=False)
    tier: Series[str] = pa.Field(isin=VALID_TIERS)
    distance_km: Series[float] = pa.Field(ge=0.0, le=3.5)
    gbp_rating: Series[float] = pa.Field(ge=1.0, le=5.0)
    gbp_review_count: Series[int] = pa.Field(ge=0)
    reviews_last_90d: Series[int] = pa.Field(ge=0)
    owner_response_rate_pct: Series[float] = pa.Field(ge=0.0, le=100.0)
    has_membership_program: Series[bool] = pa.Field(nullable=False)
    offers_online_booking: Series[bool] = pa.Field(nullable=False)

    @pa.dataframe_check
    def check_brick_and_mortar_within_catchment(cls, df):
        """Enforce 3.0 km hyperlocal catchment radius for physical peers."""
        physical = df[df["tier"].isin(["Tier1_Organized_Chain", "Tier3_Local_Peer"])]
        return (physical["distance_km"] <= 3.0).all()

    class Config:
        strict = True
        coerce = True


class CompetitorMenuPriceSchema(pa.DataFrameModel):
    """Schema contract for manually verified / mystery-shopped competitor menu snapshots."""

    competitor_id: Series[str] = pa.Field(str_matches=r"^COMP_\d{3}$")
    service_id: Series[str] = pa.Field(str_matches=r"^SRV_\d{3}$")
    service_name: Series[str] = pa.Field(nullable=False)
    category: Series[str] = pa.Field(isin=["Hair", "Skin", "Bridal", "Essentials"])
    listed_price_inr: Series[float] = pa.Field(gt=0.0)
    includes_gst: Series[bool] = pa.Field(nullable=False)
    applicable_gst_rate: Series[float] = pa.Field(isin=[0.0, 0.05, 0.18])
    audit_date: Series[pa.DateTime] = pa.Field(nullable=False)

    class Config:
        strict = True
        coerce = True


PHYSICAL_MOAT_SCORES: dict[str, float] = {
    "SRV_001": 5.0,
    "SRV_004": 5.0,
    "SRV_005": 5.0,
    "SRV_008": 4.0,
    "SRV_002": 3.5,
    "SRV_006": 3.5,
    "SRV_009": 2.5,
    "SRV_003": 1.5,
    "SRV_007": 1.0,
}


def generate_synthetic_competitor_audit(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a calibrated 3-tier urban Indian catchment audit (anonymized aliases)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = get_illustrative_indian_salon_catalog()

    profiles = pd.DataFrame(
        [
            ("COMP_000", "Client-Salon", "Client", 0.0, 4.5, 210, 26, 48.0, False, False),
            (
                "COMP_001",
                "Chain-A (National)",
                "Tier1_Organized_Chain",
                1.2,
                4.4,
                940,
                72,
                86.0,
                True,
                True,
            ),
            (
                "COMP_002",
                "Chain-B (National)",
                "Tier1_Organized_Chain",
                2.1,
                4.2,
                680,
                51,
                74.0,
                True,
                True,
            ),
            (
                "COMP_003",
                "Chain-C (Regional)",
                "Tier1_Organized_Chain",
                2.6,
                4.3,
                520,
                38,
                65.0,
                True,
                True,
            ),
            ("COMP_004", "AtHome-App-1", "Tier2_AtHome_App", 0.0, 4.7, 1500, 140, 92.0, True, True),
            ("COMP_005", "AtHome-App-2", "Tier2_AtHome_App", 0.0, 4.6, 1100, 115, 88.0, True, True),
            (
                "COMP_006",
                "LocalPeer-1 (Unisex)",
                "Tier3_Local_Peer",
                0.6,
                4.1,
                135,
                14,
                20.0,
                False,
                False,
            ),
            (
                "COMP_007",
                "LocalPeer-2 (Budget)",
                "Tier3_Local_Peer",
                1.4,
                3.8,
                82,
                9,
                10.0,
                False,
                False,
            ),
            (
                "COMP_008",
                "LocalPeer-3 (Boutique)",
                "Tier3_Local_Peer",
                1.9,
                4.6,
                260,
                31,
                70.0,
                False,
                True,
            ),
        ],
        columns=[
            "competitor_id",
            "public_alias",
            "tier",
            "distance_km",
            "gbp_rating",
            "gbp_review_count",
            "reviews_last_90d",
            "owner_response_rate_pct",
            "has_membership_program",
            "offers_online_booking",
        ],
    )
    profiles = CompetitorProfileSchema.validate(profiles)

    tier_multipliers: dict[str, dict[str, float]] = {
        "COMP_000": {"Hair": 1.00, "Skin": 1.00, "Bridal": 1.00, "Essentials": 1.00},
        "COMP_001": {"Hair": 1.38, "Skin": 1.35, "Bridal": 1.45, "Essentials": 1.30},
        "COMP_002": {"Hair": 1.24, "Skin": 1.20, "Bridal": 1.28, "Essentials": 1.18},
        "COMP_003": {"Hair": 1.18, "Skin": 1.15, "Bridal": 1.22, "Essentials": 1.12},
        "COMP_004": {"Hair": 0.92, "Skin": 0.84, "Bridal": 0.88, "Essentials": 0.78},
        "COMP_005": {"Hair": 0.86, "Skin": 0.79, "Bridal": 0.82, "Essentials": 0.72},
        "COMP_006": {"Hair": 0.92, "Skin": 0.90, "Bridal": 0.85, "Essentials": 0.90},
        "COMP_007": {"Hair": 0.78, "Skin": 0.75, "Bridal": 0.72, "Essentials": 0.75},
        "COMP_008": {"Hair": 1.12, "Skin": 1.14, "Bridal": 1.15, "Essentials": 1.05},
    }

    audit_dt = pd.Timestamp("2026-12-01")
    price_rows = []
    for _, comp in profiles.iterrows():
        cid = comp["competitor_id"]
        tier = comp["tier"]
        for _, srv in catalog.iterrows():
            if tier == "Tier2_AtHome_App" and srv["service_id"] in {"SRV_004", "SRV_005"}:
                continue
            mult = tier_multipliers[cid][srv["category"]]
            listed = round(float(srv["net_price_inr"]) * mult, -1)
            gst_rate = 0.0 if cid in {"COMP_006", "COMP_007"} else 0.05
            incl_gst = tier in {"Tier2_AtHome_App", "Tier3_Local_Peer"}
            price_rows.append(
                {
                    "competitor_id": cid,
                    "service_id": srv["service_id"],
                    "service_name": srv["service_name"],
                    "category": srv["category"],
                    "listed_price_inr": listed,
                    "includes_gst": incl_gst,
                    "applicable_gst_rate": gst_rate,
                    "audit_date": audit_dt,
                }
            )

    prices = CompetitorMenuPriceSchema.validate(pd.DataFrame(price_rows))
    profiles.to_parquet(output_dir / "competitor_profiles.parquet", index=False)
    prices.to_parquet(output_dir / "competitor_menu_prices.parquet", index=False)
    return profiles, prices


def run_competitor_analysis(
    data_dir: Path,
    client_id: str = "COMP_000",
) -> dict[str, pd.DataFrame]:
    """Execute 3-tier price-parity, GBP trust velocity, white-space, and at-home moat audit."""
    profiles = CompetitorProfileSchema.validate(
        pd.read_parquet(data_dir / "competitor_profiles.parquet")
    )
    prices = CompetitorMenuPriceSchema.validate(
        pd.read_parquet(data_dir / "competitor_menu_prices.parquet")
    )
    catalog_econ = compute_service_unit_economics(
        get_illustrative_indian_salon_catalog(), regime=TaxRegimeConfig()
    )

    con = duckdb.connect(database=":memory:")
    con.register("prof", profiles)
    con.register("prc", prices)

    parity_df = con.execute(
        f"""
        WITH norm AS (
            SELECT
                competitor_id,
                service_id,
                category,
                CASE
                    WHEN includes_gst THEN listed_price_inr
                    ELSE listed_price_inr * (1.0 + applicable_gst_rate)
                END AS checkout_price_inr
            FROM prc
        ),
        client_base AS (
            SELECT service_id, checkout_price_inr AS client_checkout_inr
            FROM norm
            WHERE competitor_id = '{client_id}'
        ),
        indexed AS (
            SELECT
                n.competitor_id,
                n.service_id,
                n.category,
                100.0 * n.checkout_price_inr / b.client_checkout_inr AS sku_parity_index
            FROM norm n
            JOIN client_base b ON n.service_id = b.service_id
        )
        SELECT
            p.competitor_id,
            p.public_alias,
            p.tier,
            p.distance_km,
            COUNT(i.service_id) AS matched_skus,
            ROUND(AVG(i.sku_parity_index), 1) AS overall_price_parity_index,
            ROUND(AVG(CASE WHEN i.category = 'Hair' THEN i.sku_parity_index END), 1) AS hair_parity,
            ROUND(AVG(CASE WHEN i.category = 'Skin' THEN i.sku_parity_index END), 1) AS skin_parity,
            ROUND(AVG(CASE WHEN i.category = 'Bridal' THEN i.sku_parity_index END), 1) AS bridal_parity,
            ROUND(AVG(CASE WHEN i.category = 'Essentials' THEN i.sku_parity_index END), 1) AS essentials_parity
        FROM prof p
        JOIN indexed i ON p.competitor_id = i.competitor_id
        GROUP BY
            p.competitor_id,
            p.public_alias,
            p.tier,
            p.distance_km
        ORDER BY overall_price_parity_index DESC
        """
    ).df()

    ws = profiles.merge(
        parity_df[["competitor_id", "overall_price_parity_index"]], on="competitor_id"
    ).copy()
    rating_pts = ((ws["gbp_rating"] - 1.0) / 4.0) * 45.0
    volume_pts = np.minimum(1.0, np.log1p(ws["gbp_review_count"]) / np.log1p(1000.0)) * 25.0
    recency_pts = np.minimum(1.0, ws["reviews_last_90d"] / 60.0) * 15.0
    response_pts = (ws["owner_response_rate_pct"] / 100.0) * 15.0
    ws["gbp_trust_velocity_score"] = (rating_pts + volume_pts + recency_pts + response_pts).round(1)

    def _classify_quadrant(row: pd.Series) -> str:
        parity = float(row["overall_price_parity_index"])
        trust = float(row["gbp_trust_velocity_score"])
        if parity >= 115.0 and trust >= 75.0:
            return "Premium Chain Leader"
        if 90.0 <= parity < 115.0 and trust >= 75.0:
            return "Value-Quality White Space"
        if parity >= 115.0 and trust < 75.0:
            return "Overpriced Vulnerable"
        if parity < 90.0:
            return "Budget / At-Home Convenience"
        return "Mid-Tier Contested"

    ws["strategic_quadrant"] = ws.apply(_classify_quadrant, axis=1)
    whitespace_df = (
        ws[
            [
                "competitor_id",
                "public_alias",
                "tier",
                "distance_km",
                "overall_price_parity_index",
                "gbp_trust_velocity_score",
                "has_membership_program",
                "offers_online_booking",
                "strategic_quadrant",
            ]
        ]
        .sort_values("gbp_trust_velocity_score", ascending=False)
        .reset_index(drop=True)
    )

    athome_prices = prices.merge(profiles[["competitor_id", "tier"]], on="competitor_id").assign(
        checkout_price_inr=lambda d: np.where(
            d["includes_gst"],
            d["listed_price_inr"],
            d["listed_price_inr"] * (1.0 + d["applicable_gst_rate"]),
        )
    )
    client_px = athome_prices[athome_prices["competitor_id"] == client_id].set_index("service_id")[
        "checkout_price_inr"
    ]
    app_px = (
        athome_prices[athome_prices["tier"] == "Tier2_AtHome_App"]
        .groupby("service_id")["checkout_price_inr"]
        .mean()
    )

    moat_rows = []
    for _, row in catalog_econ.iterrows():
        sid = row["service_id"]
        c_price = float(client_px.loc[sid])
        a_price = float(app_px.loc[sid]) if sid in app_px.index else np.nan
        app_discount_pct = (
            round((1.0 - a_price / c_price) * 100.0, 1) if not np.isnan(a_price) else np.nan
        )
        moat = PHYSICAL_MOAT_SCORES[sid]
        if np.isnan(a_price) or moat >= 4.0:
            risk = "Low (Strong Physical Moat)"
            action = "Expand Volume & Hero Bundles"
        elif moat <= 2.0:
            risk = "High (At-Home Commodity Risk)"
            action = "Use as Traffic Entry Only - No Price War"
        else:
            risk = "Moderate (Experience Differentiated)"
            action = "Differentiate via Hygiene, Ambience & Add-Ons"

        moat_rows.append(
            {
                "service_id": sid,
                "service_name": row["service_name"],
                "cm_pach_inr_per_hr": round(float(row["cm_pach_current_inr"]), 0),
                "client_checkout_inr": round(c_price, 0),
                "athome_avg_checkout_inr": round(a_price, 0) if not np.isnan(a_price) else np.nan,
                "athome_price_undercut_pct": app_discount_pct,
                "physical_moat_score_5": moat,
                "substitution_risk": risk,
                "strategic_response": action,
            }
        )
    moat_df = (
        pd.DataFrame(moat_rows)
        .sort_values(["physical_moat_score_5", "cm_pach_inr_per_hr"], ascending=[False, False])
        .reset_index(drop=True)
    )

    return {
        "price_parity_matrix": parity_df,
        "whitespace_positioning": whitespace_df,
        "athome_moat_scorecard": moat_df,
    }


if __name__ == "__main__":
    twin_dir = Path("data/synthetic_twin")
    generate_synthetic_competitor_audit(twin_dir)
    results = run_competitor_analysis(twin_dir)
    for name, table in results.items():
        print(f"\n=== {name.upper()} ===")
        print(table.to_string(index=False))
