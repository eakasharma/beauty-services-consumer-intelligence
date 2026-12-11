"""Daily demand forecasting with Indian festival/wedding calendar regressors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from salon_intel.schemas import PosTransactionsSchema

MUHURAT_WINDOWS: list[tuple[str, str]] = [
    ("2025-11-01", "2025-12-14"),
    ("2026-02-01", "2026-02-28"),
    ("2026-11-21", "2026-12-15"),
]

MAJOR_FESTIVAL_DATES: list[str] = [
    "2025-10-10",
    "2025-10-20",
    "2026-03-04",
    "2026-10-29",
    "2026-11-08",
]


@dataclass(frozen=True)
class ForecastBenchmarkResult:
    """Rolling-origin cross-validation accuracy summary."""

    model_name: str
    rolling_folds: int
    horizon_days: int
    mae_visits: float
    mase_weekly: float
    mape_status: str


def build_daily_demand_with_panchang(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate completed bookings into a complete daily series with Panchang regressors."""
    tx = PosTransactionsSchema.validate(tx_df)
    comp = tx[tx["booking_status"] == "completed"].copy()
    comp["date"] = comp["transaction_ts"].dt.floor("D")

    daily_agg = comp.groupby("date", as_index=False).agg(
        completed_visits=("invoice_id", "nunique"),
        net_revenue_inr=("net_billed_inr", "sum"),
    )

    full_dates = pd.date_range(daily_agg["date"].min(), daily_agg["date"].max(), freq="D")
    df = pd.DataFrame({"date": full_dates}).merge(daily_agg, on="date", how="left")
    df["completed_visits"] = df["completed_visits"].fillna(0.0)
    df["net_revenue_inr"] = df["net_revenue_inr"].fillna(0.0)

    df["dow"] = df["date"].dt.day_of_week
    df["is_weekly_off"] = (df["date"].dt.day_name() == "Tuesday").astype(float)
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(float)
    df["is_friday"] = (df["dow"] == 4).astype(float)
    doy = df["date"].dt.day_of_year.to_numpy(dtype=float)
    df["sin_annual"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_annual"] = np.cos(2.0 * np.pi * doy / 365.25)

    is_muhurat = np.zeros(len(df), dtype=float)
    for start_s, end_s in MUHURAT_WINDOWS:
        mask = (df["date"] >= pd.Timestamp(start_s)) & (df["date"] <= pd.Timestamp(end_s))
        is_muhurat = np.maximum(is_muhurat, mask.astype(float))
    df["is_panchang_muhurat"] = is_muhurat

    fest_ramp = np.zeros(len(df), dtype=float)
    for f_str in MAJOR_FESTIVAL_DATES:
        f_dt = pd.Timestamp(f_str)
        days_before = (f_dt - df["date"]).dt.days
        ramp = np.where((days_before >= 0) & (days_before <= 7), 1.0 - (days_before / 8.0), 0.0)
        fest_ramp = np.maximum(fest_ramp, ramp)
    df["festival_7d_ramp"] = fest_ramp

    df["lag_7d_visits"] = df["completed_visits"].shift(7).bfill()
    df["lag_14d_visits"] = df["completed_visits"].shift(14).bfill()
    df["rolling_28d_mean"] = (
        df["completed_visits"].shift(14).rolling(28, min_periods=1).mean().bfill()
    )
    return df


def compute_mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray, m: int = 7) -> float:
    """Compute Mean Absolute Scaled Error (Hyndman & Koehler, 2006) with seasonal period m=7."""
    if len(y_train) <= m:
        raise ValueError("Training window must exceed seasonal period m")
    scale = float(np.mean(np.abs(y_train[m:] - y_train[:-m])))
    if scale <= 1e-9:
        return float(np.mean(np.abs(y_true - y_pred)))
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def run_rolling_origin_forecast_benchmark(
    data_dir: Path,
    n_folds: int = 4,
    horizon_days: int = 14,
) -> dict[str, object]:
    """Compare Seasonal Naive, Gregorian Ridge, and Panchang-Aware Ridge on rolling-origin MASE."""
    tx_df = pd.read_parquet(data_dir / "pos_transactions.parquet")
    daily = build_daily_demand_with_panchang(tx_df)

    gregorian_cols = [
        "is_weekly_off",
        "is_weekend",
        "is_friday",
        "sin_annual",
        "cos_annual",
        "lag_7d_visits",
        "lag_14d_visits",
        "rolling_28d_mean",
    ]
    panchang_cols = gregorian_cols + ["is_panchang_muhurat", "festival_7d_ramp"]

    n_total = len(daily)
    min_train = n_total - (n_folds * horizon_days)
    if min_train < 120:
        raise ValueError("Insufficient history for rolling-origin evaluation")

    fold_records: dict[str, list[tuple[float, float]]] = {
        "Seasonal_Naive_7d": [],
        "Gregorian_Ridge": [],
        "Panchang_Aware_Ridge": [],
    }

    has_zero_days = bool((daily["completed_visits"] == 0.0).any())
    mape_status = "Undefined (Zero-Booking Off-Days)" if has_zero_days else "Finite"

    for fold in range(n_folds):
        split_idx = min_train + fold * horizon_days
        train_df = daily.iloc[:split_idx]
        test_df = daily.iloc[split_idx : split_idx + horizon_days]

        y_train = train_df["completed_visits"].to_numpy()
        y_test = test_df["completed_visits"].to_numpy()
        off_mask = test_df["is_weekly_off"].to_numpy() == 1.0

        naive_pred = test_df["lag_7d_visits"].to_numpy()
        fold_records["Seasonal_Naive_7d"].append(
            (float(np.mean(np.abs(y_test - naive_pred))), compute_mase(y_test, naive_pred, y_train))
        )

        greg_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))])
        greg_pipe.fit(train_df[gregorian_cols], y_train)
        greg_pred = np.where(
            off_mask, 0.0, np.maximum(0.0, greg_pipe.predict(test_df[gregorian_cols]))
        )
        fold_records["Gregorian_Ridge"].append(
            (float(np.mean(np.abs(y_test - greg_pred))), compute_mase(y_test, greg_pred, y_train))
        )

        pan_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))])
        pan_pipe.fit(train_df[panchang_cols], y_train)
        pan_pred = np.where(
            off_mask, 0.0, np.maximum(0.0, pan_pipe.predict(test_df[panchang_cols]))
        )
        fold_records["Panchang_Aware_Ridge"].append(
            (float(np.mean(np.abs(y_test - pan_pred))), compute_mase(y_test, pan_pred, y_train))
        )

    summary_rows = []
    for name, vals in fold_records.items():
        summary_rows.append(
            ForecastBenchmarkResult(
                model_name=name,
                rolling_folds=n_folds,
                horizon_days=horizon_days,
                mae_visits=round(float(np.mean([v[0] for v in vals])), 3),
                mase_weekly=round(float(np.mean([v[1] for v in vals])), 3),
                mape_status=mape_status,
            ).__dict__
        )

    final_model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))])
    final_model.fit(daily[panchang_cols], daily["completed_visits"].to_numpy())
    muhurat_coef = float(
        final_model.named_steps["model"].coef_[panchang_cols.index("is_panchang_muhurat")]
    )

    return {
        "benchmark_table": pd.DataFrame(summary_rows)
        .sort_values("mase_weekly")
        .reset_index(drop=True),
        "daily_series": daily,
        "muhurat_standardized_effect": round(muhurat_coef, 3),
    }


if __name__ == "__main__":
    res = run_rolling_origin_forecast_benchmark(Path("data/synthetic_twin"))
    print("=== ROLLING-ORIGIN DEMAND FORECAST BENCHMARK (MASE) ===")
    print(res["benchmark_table"].to_string(index=False))
    print(f"Standardized Panchang Muhurat Uplift Coefficient: {res['muhurat_standardized_effect']}")
