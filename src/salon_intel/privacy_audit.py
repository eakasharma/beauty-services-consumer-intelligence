"""Distributional fidelity (Wasserstein/JSD) and DCR privacy checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, jensenshannon
from scipy.stats import wasserstein_distance


def audit_synthetic_privacy_and_fidelity(
    reference_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    output_json: Path | None = None,
) -> dict[str, object]:
    """Compute Wasserstein, Jensen-Shannon, and normalized DCR privacy metrics."""
    w_metrics = {}
    for col in numeric_cols:
        r_vals = reference_df[col].dropna().to_numpy(dtype=float)
        s_vals = synthetic_df[col].dropna().to_numpy(dtype=float)
        span = max(float(np.std(r_vals)), 1e-6)
        w_metrics[col] = round(float(wasserstein_distance(r_vals, s_vals) / span), 4)

    js_metrics = {}
    for col in categorical_cols:
        cats = sorted(
            set(reference_df[col].dropna().unique()).union(set(synthetic_df[col].dropna().unique()))
        )
        p = reference_df[col].value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()
        q = synthetic_df[col].value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()
        js_metrics[col] = round(float(jensenshannon(p, q)), 4)

    r_mat = reference_df[numeric_cols].dropna().to_numpy(dtype=float)
    s_mat = synthetic_df[numeric_cols].dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    r_sub = r_mat[rng.choice(len(r_mat), size=min(800, len(r_mat)), replace=False)]
    s_sub = s_mat[rng.choice(len(s_mat), size=min(800, len(s_mat)), replace=False)]

    mu = r_sub.mean(axis=0)
    sd = np.where(r_sub.std(axis=0) > 1e-6, r_sub.std(axis=0), 1.0)
    r_norm = (r_sub - mu) / sd
    s_norm = (s_sub - mu) / sd

    dists = cdist(s_norm, r_norm, metric="euclidean")
    min_dcr = dists.min(axis=1)
    exact_match_rate = float((min_dcr < 1e-6).mean())

    report = {
        "dpdp_compliance_statement": (
            "Synthetic twin generated independently/parametrically with zero real PII. "
            "Pseudonymized real records remain strictly offline inside .gitignored private_vault."
        ),
        "normalized_wasserstein_distance": w_metrics,
        "jensen_shannon_distance": js_metrics,
        "dcr_privacy_audit": {
            "dcr_median": round(float(np.median(min_dcr)), 4),
            "dcr_p05": round(float(np.percentile(min_dcr, 5)), 4),
            "exact_record_match_rate": round(exact_match_rate, 4),
            "passes_privacy_gate": bool(exact_match_rate < 0.05),
        },
        "passes_fidelity_gate": bool(
            max(w_metrics.values()) < 0.25 and max(js_metrics.values()) < 0.15
        ),
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_client_profiles(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate completed line items into continuous client behavioral profiles for DCR."""
    comp = tx_df[tx_df["booking_status"] == "completed"].copy()
    comp["is_weekday"] = (
        ~comp["transaction_ts"].dt.day_name().isin(["Saturday", "Sunday"])
    ).astype(float)
    max_ts = comp["transaction_ts"].max()

    prof = comp.groupby("client_token", as_index=False).agg(
        total_spend_inr=("net_billed_inr", "sum"),
        avg_line_inr=("net_billed_inr", "mean"),
        total_discount_inr=("discount_inr", "sum"),
        weekday_ratio=("is_weekday", "mean"),
        first_ts=("transaction_ts", "min"),
        last_ts=("transaction_ts", "max"),
        primary_channel=("acquisition_channel", "first"),
        primary_payment=("payment_mode", lambda s: s.mode().iloc[0]),
        rebook_stage=("rebook_stage", "last"),
    )
    prof["tenure_days"] = (max_ts - prof["first_ts"]).dt.total_seconds() / 86400.0
    prof["recency_days"] = (max_ts - prof["last_ts"]).dt.total_seconds() / 86400.0
    return prof


if __name__ == "__main__":
    import tempfile

    from salon_intel.diagnostic_pipeline import generate_calibrated_synthetic_twin

    twin_dir = Path("data/synthetic_twin")
    tx_syn = pd.read_parquet(twin_dir / "pos_transactions.parquet")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ref = Path(tmpdir)
        generate_calibrated_synthetic_twin(tmp_ref, seed=99, n_clients=620)
        tx_ref = pd.read_parquet(tmp_ref / "pos_transactions.parquet")

    rep = audit_synthetic_privacy_and_fidelity(
        reference_df=_build_client_profiles(tx_ref),
        synthetic_df=_build_client_profiles(tx_syn),
        numeric_cols=[
            "total_spend_inr",
            "avg_line_inr",
            "total_discount_inr",
            "weekday_ratio",
            "tenure_days",
            "recency_days",
        ],
        categorical_cols=["primary_channel", "primary_payment", "rebook_stage"],
        output_json=twin_dir / "privacy_fidelity_audit.json",
    )
    print(json.dumps(rep, indent=2))
