"""Pandera schemas for salon catalog, POS transactions, and chair capacity."""

from __future__ import annotations

import pandera.pandas as pa
from pandera.typing import Series

VALID_CATEGORIES = ["Hair", "Skin", "Bridal", "Essentials", "Retail"]
VALID_STATUSES = ["completed", "cancelled", "no_show"]
VALID_REBOOK_STAGES = ["not_rebooked", "first_rebook", "second_plus_rebook"]
VALID_CHANNELS = ["walk_in", "google_maps", "instagram", "referral", "whatsapp", "repeat"]
VALID_PAYMENTS = ["upi", "card", "cash"]
VALID_SERVICE_SACS = ["999721", "999722", "999723"]


class ServiceCatalogSchema(pa.DataFrameModel):
    """Schema contract for the salon service & retail catalog."""

    service_id: Series[str] = pa.Field(unique=True, str_matches=r"^SRV_\d{3}$")
    service_name: Series[str] = pa.Field(nullable=False)
    category: Series[str] = pa.Field(isin=VALID_CATEGORIES)
    sac_hsn_code: Series[str] = pa.Field(str_matches=r"^\d{4,8}$")
    net_price_inr: Series[float] = pa.Field(gt=0.0, le=250000.0)
    consumable_cost_pre_gst_inr: Series[float] = pa.Field(ge=0.0)
    input_gst_rate: Series[float] = pa.Field(ge=0.0, le=0.28)
    stylist_commission_rate: Series[float] = pa.Field(ge=0.0, le=0.60)
    duration_hours: Series[float] = pa.Field(gt=0.0, le=12.0)
    is_service: Series[bool] = pa.Field(nullable=False)

    @pa.dataframe_check
    def check_service_sac_codes(cls, df):
        """Ensure all salon services carry valid Indian SAC codes (999721/999722/999723)."""
        services = df[df["is_service"]]
        return services["sac_hsn_code"].isin(VALID_SERVICE_SACS).all()

    @pa.dataframe_check
    def check_consumables_below_price(cls, df):
        """Flag pricing anomalies where base consumables exceed net menu price."""
        return (df["consumable_cost_pre_gst_inr"] < df["net_price_inr"]).all()

    class Config:
        strict = True
        coerce = True


class PosTransactionsSchema(pa.DataFrameModel):
    """Schema contract for POS booking and invoice line-items (zero PII fields)."""

    invoice_id: Series[str] = pa.Field(nullable=False)
    line_item_id: Series[str] = pa.Field(unique=True, nullable=False)
    transaction_ts: Series[pa.DateTime] = pa.Field(nullable=False)
    client_token: Series[str] = pa.Field(str_matches=r"^(SYN|LCL)_CUST_\d{5}$")
    service_id: Series[str] = pa.Field(str_matches=r"^SRV_\d{3}$")
    stylist_id: Series[str] = pa.Field(str_matches=r"^STY_\d{2}$")
    chair_id: Series[str] = pa.Field(str_matches=r"^CHR_\d{2}$")
    booking_status: Series[str] = pa.Field(isin=VALID_STATUSES)
    rebook_stage: Series[str] = pa.Field(isin=VALID_REBOOK_STAGES)
    acquisition_channel: Series[str] = pa.Field(isin=VALID_CHANNELS)
    discount_inr: Series[float] = pa.Field(ge=0.0)
    net_billed_inr: Series[float] = pa.Field(ge=0.0)
    output_gst_rate: Series[float] = pa.Field(isin=[0.0, 0.05, 0.12, 0.18])
    payment_mode: Series[str] = pa.Field(isin=VALID_PAYMENTS)
    csat_score: Series[float] = pa.Field(nullable=True, ge=1.0, le=5.0)

    @pa.dataframe_check
    def check_cancelled_zero_billing(cls, df):
        """Cancelled or no-show records must not inflate realized service revenue."""
        uncompleted = df[df["booking_status"].isin(["cancelled", "no_show"])]
        if uncompleted.empty:
            return True
        return (uncompleted["net_billed_inr"] == 0.0).all()

    class Config:
        strict = True
        coerce = True


class CapacityScheduleSchema(pa.DataFrameModel):
    """Hourly chair availability calendar used to compute RevPACH and CM-PACH."""

    date: Series[pa.DateTime] = pa.Field(nullable=False)
    day_of_week: Series[str] = pa.Field(
        isin=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    hour_of_day: Series[int] = pa.Field(ge=9, le=21)
    active_chairs: Series[int] = pa.Field(ge=0, le=50)
    is_salon_open: Series[bool] = pa.Field(nullable=False)

    class Config:
        strict = True
        coerce = True
