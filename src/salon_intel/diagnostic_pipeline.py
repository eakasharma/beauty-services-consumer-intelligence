"""Synthetic data generator and DuckDB diagnostic aggregations."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from salon_intel.gst_unit_economics import (
    TaxRegimeConfig,
    compute_service_unit_economics,
    get_illustrative_indian_salon_catalog,
)
from salon_intel.schemas import (
    CapacityScheduleSchema,
    PosTransactionsSchema,
    ServiceCatalogSchema,
)


def generate_calibrated_synthetic_twin(
    output_dir: Path,
    seed: int = 42,
    n_clients: int = 620,
    start_date: str = "2025-10-01",
    end_date: str = "2026-09-30",
) -> dict[str, Path]:
    """Generate a DPDP-safe synthetic urban Indian salon dataset (12 months).

    Encodes realistic urban Indian salon mechanics:
    - Tuesday weekly off-day & weekday midday under-utilization (~38-45%)
    - Weekend peaks & Nov-Dec / Feb wedding muhurat demand surges
    - 42% repeat clients generating ~78-82% of revenue (Pareto concentration)
    - First-rebook cancellation artifact (~68-72%) vs. committed 2nd+ rebooks (~4%)
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog = get_illustrative_indian_salon_catalog()
    ServiceCatalogSchema.validate(catalog)

    dates = pd.date_range(start_date, end_date, freq="D")
    capacity_rows = []
    for dt in dates:
        dow = dt.day_name()
        is_open = dow != "Tuesday"
        for hr in range(10, 20):
            capacity_rows.append(
                {
                    "date": dt,
                    "day_of_week": dow,
                    "hour_of_day": hr,
                    "active_chairs": 4 if is_open else 0,
                    "is_salon_open": is_open,
                }
            )
    capacity_df = CapacityScheduleSchema.validate(pd.DataFrame(capacity_rows))

    client_tokens = [f"SYN_CUST_{i:05d}" for i in range(1, n_clients + 1)]
    client_weights = rng.pareto(a=1.8, size=n_clients) + 0.15
    client_weights /= client_weights.sum()

    srv_probs = np.array([0.02, 0.17, 0.15, 0.08, 0.06, 0.16, 0.22, 0.07, 0.07])
    srv_probs /= srv_probs.sum()
    srv_lookup = catalog.set_index("service_id").to_dict("index")

    tx_rows = []
    inv_counter = 1
    line_counter = 1
    client_visit_counts: dict[str, int] = {}

    muhurat_months = {10, 11, 12, 2}

    for dt in dates:
        dow = dt.day_name()
        if dow == "Tuesday":
            continue

        base_lambda = 14.5 if dow in {"Saturday", "Sunday"} else 7.8
        if dt.month in muhurat_months:
            base_lambda *= 1.32

        n_daily_bookings = int(rng.poisson(base_lambda))
        for _ in range(n_daily_bookings):
            client = str(rng.choice(client_tokens, p=client_weights))
            prior_visits = client_visit_counts.get(client, 0)

            if dow in {"Saturday", "Sunday"}:
                hr_probs = np.array([0.07, 0.12, 0.13, 0.12, 0.11, 0.12, 0.13, 0.10, 0.06, 0.04])
            else:
                hr_probs = np.array([0.08, 0.06, 0.05, 0.06, 0.09, 0.14, 0.17, 0.16, 0.12, 0.07])
            hour = int(rng.choice(np.arange(10, 20), p=hr_probs))
            minute = int(rng.choice([0, 15, 30, 45]))
            ts = dt + pd.Timedelta(hours=hour, minutes=minute)

            if prior_visits == 0:
                rebook_stage = "not_rebooked"
                cancel_prob = 0.16
                channel = str(
                    rng.choice(
                        ["walk_in", "google_maps", "instagram", "referral", "whatsapp"],
                        p=[0.36, 0.28, 0.14, 0.15, 0.07],
                    )
                )
            elif prior_visits == 1:
                rebook_stage = str(rng.choice(["first_rebook", "not_rebooked"], p=[0.42, 0.58]))
                cancel_prob = 0.70 if rebook_stage == "first_rebook" else 0.18
                channel = "repeat"
            else:
                rebook_stage = str(
                    rng.choice(["second_plus_rebook", "not_rebooked"], p=[0.60, 0.40])
                )
                cancel_prob = 0.04 if rebook_stage == "second_plus_rebook" else 0.14
                channel = "repeat"

            roll = rng.random()
            if roll < cancel_prob * 0.8:
                status = "cancelled"
            elif roll < cancel_prob:
                status = "no_show"
            else:
                status = "completed"

            primary_srv = str(rng.choice(catalog["service_id"].values, p=srv_probs))
            basket = [primary_srv]
            if primary_srv == "SRV_004" and rng.random() < 0.58:
                basket.append("SRV_008")
            elif primary_srv == "SRV_002" and rng.random() < 0.38:
                basket.append("SRV_009")
            elif primary_srv != "SRV_007" and rng.random() < 0.35:
                basket.append("SRV_007")

            inv_id = f"INV_{inv_counter:06d}"
            inv_counter += 1
            stylist_id = f"STY_{rng.integers(1, 6):02d}"
            chair_id = f"CHR_{rng.integers(1, 5):02d}"
            payment = str(rng.choice(["upi", "card", "cash"], p=[0.66, 0.19, 0.15]))

            for srv_id in basket:
                price = float(srv_lookup[srv_id]["net_price_inr"])
                disc = round(price * float(rng.choice([0.0, 0.05, 0.10], p=[0.78, 0.12, 0.10])), 2)
                net_billed = 0.0 if status != "completed" else round(price - disc, 2)
                csat = (
                    float(rng.choice([3.0, 4.0, 4.5, 5.0], p=[0.10, 0.25, 0.30, 0.35]))
                    if (status == "completed" and rng.random() < 0.42)
                    else np.nan
                )
                tx_rows.append(
                    {
                        "invoice_id": inv_id,
                        "line_item_id": f"LN_{line_counter:07d}",
                        "transaction_ts": ts,
                        "client_token": client,
                        "service_id": srv_id,
                        "stylist_id": stylist_id,
                        "chair_id": chair_id,
                        "booking_status": status,
                        "rebook_stage": rebook_stage,
                        "acquisition_channel": channel,
                        "discount_inr": 0.0 if status != "completed" else disc,
                        "net_billed_inr": net_billed,
                        "output_gst_rate": 0.05,
                        "payment_mode": payment,
                        "csat_score": csat,
                    }
                )
                line_counter += 1

            if status == "completed":
                client_visit_counts[client] = prior_visits + 1

    tx_df = PosTransactionsSchema.validate(pd.DataFrame(tx_rows))

    paths = {
        "catalog": output_dir / "service_catalog.parquet",
        "transactions": output_dir / "pos_transactions.parquet",
        "capacity": output_dir / "capacity_schedule.parquet",
    }
    catalog.to_parquet(paths["catalog"], index=False)
    tx_df.to_parquet(paths["transactions"], index=False)
    capacity_df.to_parquet(paths["capacity"], index=False)
    return paths


def run_business_diagnostic(
    data_dir: Path,
    regime: TaxRegimeConfig | None = None,
    publish_indexed_only: bool = True,
) -> dict[str, pd.DataFrame]:
    regime = regime or TaxRegimeConfig()
    """Execute all 8 diagnostic pillars via DuckDB over validated Parquet tables."""
    catalog_raw = pd.read_parquet(data_dir / "service_catalog.parquet")
    tx_df = PosTransactionsSchema.validate(pd.read_parquet(data_dir / "pos_transactions.parquet"))
    cap_df = CapacityScheduleSchema.validate(
        pd.read_parquet(data_dir / "capacity_schedule.parquet")
    )

    unit_econ_df = compute_service_unit_economics(catalog_raw, regime=regime)

    con = duckdb.connect(database=":memory:")
    con.register("tx", tx_df)
    con.register("cat", unit_econ_df)
    con.register("cap", cap_df)

    monthly_df = con.execute(
        """
        WITH base AS (
            SELECT
                DATE_TRUNC('month', transaction_ts) AS month,
                COUNT(DISTINCT invoice_id) AS completed_visits,
                SUM(net_billed_inr) AS net_revenue_inr,
                SUM(net_billed_inr) / NULLIF(COUNT(DISTINCT invoice_id), 0) AS avg_ticket_inr,
                AVG(csat_score) AS avg_csat
            FROM tx
            WHERE booking_status = 'completed'
            GROUP BY 1
            ORDER BY 1
        )
        SELECT
            month,
            completed_visits,
            ROUND(net_revenue_inr, 2) AS net_revenue_inr,
            ROUND(100.0 * net_revenue_inr / FIRST_VALUE(net_revenue_inr) OVER (ORDER BY month), 1)
                AS revenue_index_base100,
            ROUND(avg_ticket_inr, 2) AS avg_ticket_inr,
            ROUND(avg_csat, 2) AS avg_csat
        FROM base
        """
    ).df()

    service_perf_df = con.execute(
        """
        SELECT
            c.service_id,
            c.service_name,
            c.category,
            c.sac_hsn_code,
            COUNT(*) AS completed_units,
            ROUND(SUM(t.net_billed_inr), 2) AS realized_revenue_inr,
            ROUND(SUM(c.duration_hours), 1) AS chair_hours_consumed,
            ROUND(c.cm_current_pct, 1) AS post_gst_cm_pct,
            ROUND(c.itc_loss_margin_drag_pp, 1) AS gst_itc_drag_pp,
            ROUND(c.cm_pach_current_inr, 0) AS cm_pach_inr_per_hr,
            ROUND(SUM(t.net_billed_inr * (c.cm_current_pct / 100.0)), 2) AS est_contribution_inr
        FROM tx t
        JOIN cat c ON t.service_id = c.service_id
        WHERE t.booking_status = 'completed'
        GROUP BY
            c.service_id,
            c.service_name,
            c.category,
            c.sac_hsn_code,
            c.cm_current_pct,
            c.itc_loss_margin_drag_pp,
            c.cm_pach_current_inr
        ORDER BY cm_pach_inr_per_hr DESC
        """
    ).df()

    utilization_df = con.execute(
        """
        WITH avail AS (
            SELECT
                day_of_week,
                hour_of_day,
                SUM(active_chairs) AS available_chair_hours
            FROM cap
            WHERE is_salon_open
            GROUP BY 1, 2
        ),
        booked AS (
            SELECT
                DAYNAME(t.transaction_ts) AS day_of_week,
                EXTRACT(HOUR FROM t.transaction_ts) AS hour_of_day,
                SUM(c.duration_hours) AS booked_chair_hours
            FROM tx t
            JOIN cat c ON t.service_id = c.service_id
            WHERE t.booking_status = 'completed'
            GROUP BY 1, 2
        )
        SELECT
            a.day_of_week,
            a.hour_of_day,
            a.available_chair_hours,
            ROUND(COALESCE(b.booked_chair_hours, 0), 1) AS booked_chair_hours,
            ROUND(100.0 * COALESCE(b.booked_chair_hours, 0) / NULLIF(a.available_chair_hours, 0), 1)
                AS utilization_pct
        FROM avail a
        LEFT JOIN booked b
            ON a.day_of_week = b.day_of_week AND a.hour_of_day = b.hour_of_day
        ORDER BY a.day_of_week, a.hour_of_day
        """
    ).df()

    pareto_df = con.execute(
        """
        WITH client_agg AS (
            SELECT
                client_token,
                COUNT(DISTINCT invoice_id) AS visits,
                SUM(net_billed_inr) AS total_spend
            FROM tx
            WHERE booking_status = 'completed'
            GROUP BY 1
        )
        SELECT
            CASE WHEN visits > 1 THEN 'Repeat Clients (2+ Visits)' ELSE 'One-Time Clients (1 Visit)' END
                AS client_group,
            COUNT(*) AS client_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS client_share_pct,
            ROUND(100.0 * SUM(total_spend) / SUM(SUM(total_spend)) OVER (), 1) AS revenue_share_pct
        FROM client_agg
        GROUP BY 1
        """
    ).df()

    rebook_audit_df = con.execute(
        """
        SELECT
            rebook_stage,
            COUNT(DISTINCT invoice_id) AS total_bookings,
            ROUND(
                100.0 * COUNT(DISTINCT CASE WHEN booking_status != 'completed' THEN invoice_id END)
                / NULLIF(COUNT(DISTINCT invoice_id), 0),
                1
            ) AS cancellation_or_noshow_pct
        FROM tx
        GROUP BY 1
        ORDER BY cancellation_or_noshow_pct DESC
        """
    ).df()

    channel_df = con.execute(
        """
        SELECT
            acquisition_channel,
            COUNT(DISTINCT invoice_id) AS completed_visits,
            ROUND(100.0 * COUNT(DISTINCT invoice_id) / SUM(COUNT(DISTINCT invoice_id)) OVER (), 1)
                AS visit_share_pct,
            ROUND(AVG(csat_score), 2) AS avg_csat
        FROM tx
        WHERE booking_status = 'completed'
        GROUP BY 1
        ORDER BY completed_visits DESC
        """
    ).df()

    if publish_indexed_only:
        monthly_df = monthly_df.drop(columns=["net_revenue_inr"])
        service_perf_df["revenue_share_pct"] = (
            100.0
            * service_perf_df["realized_revenue_inr"]
            / service_perf_df["realized_revenue_inr"].sum()
        ).round(1)
        service_perf_df = service_perf_df.drop(
            columns=["realized_revenue_inr", "est_contribution_inr"]
        )

    return {
        "monthly_trend": monthly_df,
        "service_performance": service_perf_df,
        "utilization_heatmap": utilization_df,
        "retention_pareto": pareto_df,
        "rebook_cancellation_audit": rebook_audit_df,
        "acquisition_channels": channel_df,
    }


if __name__ == "__main__":
    twin_dir = Path("data/synthetic_twin")
    generate_calibrated_synthetic_twin(twin_dir)
    outputs = run_business_diagnostic(twin_dir, publish_indexed_only=False)
    for name, table in outputs.items():
        print(f"\n=== {name.upper()} ===")
        print(table.head(10).to_string(index=False))
