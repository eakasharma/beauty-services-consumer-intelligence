"""Bayesian BG/NBD + Gamma-Gamma CLV estimation and behavioral clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from salon_intel.gst_unit_economics import (
    TaxRegimeConfig,
    compute_service_unit_economics,
)
from salon_intel.schemas import PosTransactionsSchema


@dataclass
class BGNBDPosterior:
    """MAP parameters and log-space Laplace posterior samples for BG/NBD."""

    r: float
    alpha: float
    a: float
    b: float
    posterior_samples: np.ndarray
    backend: str = "laplace_bayesian"


@dataclass
class GammaGammaFit:
    """Fitted Gamma-Gamma monetary model parameters."""

    p: float
    q: float
    v: float


def build_rfm_calibration_holdout(
    tx_df: pd.DataFrame,
    holdout_days: int = 90,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Split completed POS invoices into calibration and 90-day holdout RFM tables (in weeks)."""
    tx = PosTransactionsSchema.validate(tx_df)
    comp = tx[tx["booking_status"] == "completed"].copy()

    visits = (
        comp.groupby(["client_token", "invoice_id"], as_index=False)
        .agg(
            visit_ts=("transaction_ts", "min"),
            invoice_value=("net_billed_inr", "sum"),
        )
        .sort_values(["client_token", "visit_ts"])
    )

    max_ts = visits["visit_ts"].max()
    cal_end = max_ts - pd.Timedelta(days=holdout_days)

    cal_visits = visits[visits["visit_ts"] <= cal_end].copy()
    hold_visits = visits[visits["visit_ts"] > cal_end].copy()

    rows = []
    for client, grp in cal_visits.groupby("client_token"):
        grp = grp.sort_values("visit_ts")
        first_ts = grp["visit_ts"].iloc[0]
        last_ts = grp["visit_ts"].iloc[-1]
        freq = len(grp) - 1
        recency_wks = (last_ts - first_ts).total_seconds() / (7.0 * 86400.0)
        t_age_wks = (cal_end - first_ts).total_seconds() / (7.0 * 86400.0)
        repeat_spend = float(grp["invoice_value"].iloc[1:].mean()) if freq > 0 else 0.0
        avg_spend_all = float(grp["invoice_value"].mean())

        h_grp = hold_visits[hold_visits["client_token"] == client]
        rows.append(
            {
                "client_token": client,
                "frequency": int(freq),
                "recency_wks": round(float(recency_wks), 4),
                "T_wks": round(max(float(t_age_wks), 1e-4), 4),
                "monetary_repeat_inr": round(repeat_spend, 2),
                "avg_spend_all_inr": round(avg_spend_all, 2),
                "holdout_visits": len(h_grp),
                "holdout_revenue_inr": round(float(h_grp["invoice_value"].sum()), 2),
            }
        )

    return pd.DataFrame(rows), cal_end, max_ts


def _bgnbd_neg_log_posterior(
    log_params: np.ndarray,
    x: np.ndarray,
    t_x: np.ndarray,
    T: np.ndarray,
    prior_sd: float = 2.0,
) -> float:
    """Negative log-posterior of BG/NBD with weakly informative LogNormal(0, prior_sd) priors."""
    r, alpha, a, b = np.exp(np.clip(log_params, -8.0, 8.0))
    ln_a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    ln_a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    ln_a3 = -(r + x) * np.log(alpha + T)

    ln_term = np.where(
        x > 0,
        np.logaddexp(
            ln_a3,
            np.log(a) - np.log(b + np.maximum(x, 1.0) - 1.0) - (r + x) * np.log(alpha + t_x),
        ),
        ln_a3,
    )
    ll = np.sum(ln_a1 + ln_a2 + ln_term)
    log_prior = -0.5 * np.sum((log_params / prior_sd) ** 2)
    return float(-(ll + log_prior))


def _numerical_hessian(fn, theta: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference numerical Hessian for Laplace posterior covariance."""
    k = len(theta)
    H = np.zeros((k, k), dtype=float)
    f0 = fn(theta)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = eps
        H[i, i] = (fn(theta + ei) - 2.0 * f0 + fn(theta - ei)) / (eps**2)
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = eps
            val = (
                fn(theta + ei + ej)
                - fn(theta + ei - ej)
                - fn(theta - ei + ej)
                + fn(theta - ei - ej)
            ) / (4.0 * eps**2)
            H[i, j] = H[j, i] = val
    return H


def fit_bayesian_bgnbd(
    rfm_df: pd.DataFrame,
    n_posterior_draws: int = 200,
    seed: int = 42,
    use_pymc_backend: bool = False,
) -> BGNBDPosterior:
    """Fit Bayesian BG/NBD via MAP + Laplace posterior sampling (optional pymc-marketing hook)."""
    if use_pymc_backend:
        try:
            from pymc_marketing.clv import BetaGeoModel  # noqa: F401
        except ImportError:
            pass

    x = rfm_df["frequency"].to_numpy(dtype=float)
    t_x = rfm_df["recency_wks"].to_numpy(dtype=float)
    T = rfm_df["T_wks"].to_numpy(dtype=float)

    obj = lambda lp: _bgnbd_neg_log_posterior(lp, x, t_x, T)
    res = minimize(obj, x0=np.log([0.5, 4.0, 0.5, 2.0]), method="BFGS")
    map_log = res.x

    H = _numerical_hessian(obj, map_log)
    eigvals, eigvecs = np.linalg.eigh(H)
    eigvals_safe = np.maximum(eigvals, 1e-2)
    cov_log = eigvecs @ np.diag(1.0 / eigvals_safe) @ eigvecs.T

    rng = np.random.default_rng(seed)
    draws_log = rng.multivariate_normal(map_log, cov_log, size=n_posterior_draws)
    draws_pos = np.exp(np.clip(draws_log, -6.0, 6.0))
    r, alpha, a, b = np.exp(map_log)

    return BGNBDPosterior(
        r=float(r),
        alpha=float(alpha),
        a=float(a),
        b=float(b),
        posterior_samples=draws_pos,
    )


def bgnbd_predict_purchases(
    r: float,
    alpha: float,
    a: float,
    b: float,
    t_future_wks: float,
    x: np.ndarray,
    t_x: np.ndarray,
    T: np.ndarray,
) -> np.ndarray:
    """Expected repeat purchases in future horizon t_future_wks (Fader, Hardie & Lee 2005, Eq. 10)."""
    a_safe = a + 1e-4 if abs(a - 1.0) < 1e-4 else a
    z = t_future_wks / (alpha + T + t_future_wks)
    hyp = hyp2f1(r + x, b + x, a_safe + b + x - 1.0, z)
    num = ((a_safe + b + x - 1.0) / (a_safe - 1.0)) * (
        1.0 - ((alpha + T) / (alpha + T + t_future_wks)) ** (r + x) * hyp
    )
    denom = 1.0 + np.where(
        x > 0,
        (a_safe / (b + np.maximum(x, 1.0) - 1.0)) * ((alpha + T) / (alpha + t_x)) ** (r + x),
        0.0,
    )
    return np.maximum(0.0, num / denom)


def bgnbd_prob_alive(
    r: float, alpha: float, a: float, b: float, x: np.ndarray, t_x: np.ndarray, T: np.ndarray
) -> np.ndarray:
    """Conditional probability customer is still active at end of observation window (Eq. 11)."""
    denom = 1.0 + np.where(
        x > 0,
        (a / (b + np.maximum(x, 1.0) - 1.0)) * ((alpha + T) / (alpha + t_x)) ** (r + x),
        0.0,
    )
    return 1.0 / denom


def fit_gamma_gamma(rfm_df: pd.DataFrame) -> GammaGammaFit:
    """Fit Gamma-Gamma monetary value model on repeat customers (x > 0)."""
    rep = rfm_df[(rfm_df["frequency"] > 0) & (rfm_df["monetary_repeat_inr"] > 0)].copy()
    x = rep["frequency"].to_numpy(dtype=float)
    m_x = rep["monetary_repeat_inr"].to_numpy(dtype=float)

    def _neg_ll(log_params: np.ndarray) -> float:
        p = np.exp(np.clip(log_params[0], -5.0, 5.0))
        q = 1.05 + np.exp(np.clip(log_params[1], -5.0, 5.0))
        v = np.exp(np.clip(log_params[2], -5.0, 12.0))
        ll = (
            gammaln(p * x + q)
            - gammaln(p * x)
            - gammaln(q)
            + q * np.log(v)
            + (p * x - 1.0) * np.log(m_x)
            + p * x * np.log(x)
            - (p * x + q) * np.log(x * m_x + v)
        )
        prior = -0.5 * np.sum((log_params / 4.0) ** 2)
        return float(-(np.sum(ll) + prior))

    res = minimize(_neg_ll, x0=np.array([1.0, 1.0, np.log(2000.0)]), method="BFGS")
    p = float(np.exp(np.clip(res.x[0], -5.0, 5.0)))
    q = float(1.05 + np.exp(np.clip(res.x[1], -5.0, 5.0)))
    v = float(np.exp(np.clip(res.x[2], -5.0, 12.0)))
    return GammaGammaFit(p=p, q=q, v=v)


def predict_expected_monetary(gg: GammaGammaFit, x: np.ndarray, m_x: np.ndarray) -> np.ndarray:
    """Predict shrinkage-adjusted expected transaction value E[M | x, m_x]."""
    return np.where(
        x > 0,
        (gg.p * (gg.v + x * m_x)) / (gg.p * x + gg.q - 1.0),
        (gg.p * gg.v) / (gg.q - 1.0),
    )


def evaluate_temporal_holdout(
    rfm_df: pd.DataFrame,
    bg_post: BGNBDPosterior,
    gg_fit: GammaGammaFit,
    holdout_days: int = 90,
) -> dict[str, float]:
    """Evaluate 90-day temporal holdout calibration for visits and aggregate revenue."""
    hold_wks = holdout_days / 7.0
    x = rfm_df["frequency"].to_numpy(dtype=float)
    t_x = rfm_df["recency_wks"].to_numpy(dtype=float)
    T = rfm_df["T_wks"].to_numpy(dtype=float)
    m_x = rfm_df["monetary_repeat_inr"].to_numpy(dtype=float)

    pred_visits = bgnbd_predict_purchases(
        bg_post.r, bg_post.alpha, bg_post.a, bg_post.b, hold_wks, x, t_x, T
    )
    exp_m = predict_expected_monetary(gg_fit, x, m_x)
    pred_rev = pred_visits * exp_m

    actual_visits = rfm_df["holdout_visits"].to_numpy(dtype=float)
    actual_rev = rfm_df["holdout_revenue_inr"].to_numpy(dtype=float)

    visit_mae = float(np.mean(np.abs(actual_visits - pred_visits)))
    agg_visit_bias_pct = float(
        100.0 * (pred_visits.sum() - actual_visits.sum()) / max(actual_visits.sum(), 1.0)
    )
    agg_rev_bias_pct = float(
        100.0 * (pred_rev.sum() - actual_rev.sum()) / max(actual_rev.sum(), 1.0)
    )

    return {
        "n_calibration_clients": len(rfm_df),
        "holdout_days": int(holdout_days),
        "actual_holdout_visits": int(actual_visits.sum()),
        "predicted_holdout_visits": round(float(pred_visits.sum()), 1),
        "visit_mae_per_client": round(visit_mae, 3),
        "aggregate_visit_bias_pct": round(agg_visit_bias_pct, 1),
        "aggregate_revenue_bias_pct": round(agg_rev_bias_pct, 1),
    }


def run_customer_segmentation_pipeline(
    data_dir: Path,
    holdout_days: int = 90,
    n_bootstrap_ari: int = 100,
    seed: int = 42,
) -> dict[str, object]:
    """Run Bayesian CLV, temporal holdout checks, clustering stability, and persona assignment."""
    tx_df = PosTransactionsSchema.validate(pd.read_parquet(data_dir / "pos_transactions.parquet"))
    catalog_raw = pd.read_parquet(data_dir / "service_catalog.parquet")
    unit_econ = compute_service_unit_economics(catalog_raw, regime=TaxRegimeConfig())

    rfm_cal, _cal_end, max_ts = build_rfm_calibration_holdout(tx_df, holdout_days=holdout_days)
    bg_cal = fit_bayesian_bgnbd(rfm_cal, n_posterior_draws=120, seed=seed)
    gg_cal = fit_gamma_gamma(rfm_cal)
    holdout_metrics = evaluate_temporal_holdout(rfm_cal, bg_cal, gg_cal, holdout_days=holdout_days)

    rfm_full, _, _ = build_rfm_calibration_holdout(tx_df, holdout_days=0)
    bg_full = fit_bayesian_bgnbd(rfm_full, n_posterior_draws=200, seed=seed)
    gg_full = fit_gamma_gamma(rfm_full)

    x = rfm_full["frequency"].to_numpy(dtype=float)
    t_x = rfm_full["recency_wks"].to_numpy(dtype=float)
    T = rfm_full["T_wks"].to_numpy(dtype=float)
    m_x = rfm_full["monetary_repeat_inr"].to_numpy(dtype=float)

    exp_m = predict_expected_monetary(gg_full, x, m_x)
    p_alive = bgnbd_prob_alive(bg_full.r, bg_full.alpha, bg_full.a, bg_full.b, x, t_x, T)

    draws_rev = np.zeros((len(bg_full.posterior_samples), len(rfm_full)))
    for s_idx, (rs, als, a_s, bs) in enumerate(bg_full.posterior_samples):
        pred_52 = bgnbd_predict_purchases(rs, als, a_s, bs, 52.0, x, t_x, T)
        draws_rev[s_idx] = pred_52 * exp_m

    rfm_full["p_alive"] = np.round(p_alive, 3)
    rfm_full["expected_12m_visits"] = np.round(
        bgnbd_predict_purchases(bg_full.r, bg_full.alpha, bg_full.a, bg_full.b, 52.0, x, t_x, T), 2
    )
    rfm_full["expected_12m_rev_inr"] = np.round(np.mean(draws_rev, axis=0), 0)
    rfm_full["clv_12m_ci95_low_inr"] = np.round(np.percentile(draws_rev, 2.5, axis=0), 0)
    rfm_full["clv_12m_ci95_high_inr"] = np.round(np.percentile(draws_rev, 97.5, axis=0), 0)

    comp = tx_df[tx_df["booking_status"] == "completed"].merge(
        unit_econ[
            ["service_id", "category", "cm_current_pct", "cm_pach_current_inr", "net_price_inr"]
        ],
        on="service_id",
        how="left",
    )
    comp["is_weekday"] = ~comp["transaction_ts"].dt.day_name().isin(["Saturday", "Sunday"])
    comp["discount_pct"] = np.where(
        comp["net_price_inr"] > 0, comp["discount_inr"] / comp["net_price_inr"], 0.0
    )

    behav = comp.groupby("client_token", as_index=False).agg(
        last_visit_ts=("transaction_ts", "max"),
        total_visits=("invoice_id", "nunique"),
        historical_spend_inr=("net_billed_inr", "sum"),
        avg_cm_pct=("cm_current_pct", "mean"),
        avg_cm_pach_basket=("cm_pach_current_inr", "mean"),
        weekday_ratio=("is_weekday", "mean"),
        discount_sensitivity=("discount_pct", "mean"),
    )
    behav["recency_days"] = (max_ts - behav["last_visit_ts"]).dt.total_seconds() / 86400.0

    cat_pivot = comp.pivot_table(
        index="client_token",
        columns="category",
        values="net_billed_inr",
        aggfunc="sum",
        fill_value=0.0,
    )
    cat_shares = cat_pivot.div(cat_pivot.sum(axis=1).replace(0.0, 1.0), axis=0)
    for col in ["Hair", "Skin", "Bridal", "Essentials"]:
        if col not in cat_shares.columns:
            cat_shares[col] = 0.0
    cat_shares = (
        cat_shares[["Hair", "Skin", "Bridal", "Essentials"]].add_prefix("share_").reset_index()
    )

    clients = rfm_full.merge(behav, on="client_token").merge(cat_shares, on="client_token")
    clients["expected_12m_cm_clv_inr"] = np.round(
        clients["expected_12m_rev_inr"] * (clients["avg_cm_pct"] / 100.0), 0
    )

    feat_cols = [
        "recency_days",
        "total_visits",
        "avg_cm_pach_basket",
        "weekday_ratio",
        "discount_sensitivity",
        "share_Hair",
        "share_Skin",
        "share_Bridal",
        "share_Essentials",
    ]
    X_raw = clients[feat_cols].copy()
    X_raw["recency_days"] = np.log1p(np.maximum(X_raw["recency_days"], 0.0))
    X_raw["total_visits"] = np.log1p(X_raw["total_visits"])
    X_scaled = StandardScaler().fit_transform(X_raw)

    selection_rows = []
    for k in [3, 4, 5, 6]:
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=seed, n_init=3)
        gmm_labels = gmm.fit_predict(X_scaled)
        km = KMeans(n_clusters=k, init="k-means++", random_state=seed, n_init=10)
        km_labels = km.fit_predict(X_scaled)
        selection_rows.append(
            {
                "k_clusters": k,
                "gmm_bic": round(float(gmm.bic(X_scaled)), 1),
                "gmm_silhouette": round(float(silhouette_score(X_scaled, gmm_labels)), 3),
                "kmeans_silhouette": round(float(silhouette_score(X_scaled, km_labels)), 3),
            }
        )
    cluster_selection_df = pd.DataFrame(selection_rows)

    ref_km = KMeans(n_clusters=5, init="k-means++", random_state=seed, n_init=15)
    ref_labels = ref_km.fit_predict(X_scaled)
    clients["ml_cluster_id"] = ref_labels

    rng = np.random.default_rng(seed)
    n_obs = len(X_scaled)
    ari_scores = []
    for b_idx in range(n_bootstrap_ari):
        sub_idx = rng.choice(n_obs, size=int(0.85 * n_obs), replace=False)
        km_b = KMeans(n_clusters=5, init="k-means++", random_state=seed + b_idx, n_init=5)
        boot_labels = km_b.fit_predict(X_scaled[sub_idx])
        ari_scores.append(adjusted_rand_score(ref_labels[sub_idx], boot_labels))

    stability_report = {
        "n_bootstrap_iterations": n_bootstrap_ari,
        "bootstrap_ari_mean": round(float(np.mean(ari_scores)), 3),
        "bootstrap_ari_ci95_low": round(float(np.percentile(ari_scores, 2.5)), 3),
        "bootstrap_ari_ci95_high": round(float(np.percentile(ari_scores, 97.5)), 3),
    }

    clv_p75 = float(clients["expected_12m_cm_clv_inr"].quantile(0.75))
    freq_p60 = float(clients["total_visits"].quantile(0.60))
    disc_p75 = float(clients["discount_sensitivity"].quantile(0.75))

    def _assign_persona(row: pd.Series) -> str:
        if row["total_visits"] == 1 and row["recency_days"] <= 90:
            return "New Customers"
        if row["expected_12m_cm_clv_inr"] >= clv_p75 and (
            row["share_Bridal"] > 0.10 or row["avg_cm_pach_basket"] >= 1150.0
        ):
            return "Premium-Service"
        if row["total_visits"] >= max(freq_p60, 4) and row["p_alive"] >= 0.55:
            return "Regular High-Frequency"
        if row["discount_sensitivity"] >= max(disc_p75, 0.025):
            return "Price-Sensitive"
        return "Occasional / At-Risk"

    clients["commercial_persona"] = clients.apply(_assign_persona, axis=1)

    discount_ceilings = {
        "Premium-Service": (
            5.0,
            "Zero headline discounts; VIP priority slots + complimentary express scalp/glow perk",
        ),
        "Regular High-Frequency": (
            8.0,
            "Quarterly membership credits + automated 48h/24h WhatsApp rebook confirmation",
        ),
        "Price-Sensitive": (
            12.0,
            "Strict Tue-Thu 11 AM-4 PM off-peak mixed bundles only (never weekend peak)",
        ),
        "Occasional / At-Risk": (
            15.0,
            "Single-use WhatsApp reactivation voucher with 14-day expiry",
        ),
        "New Customers": (
            10.0,
            "2nd-visit checkout rebook incentive to defeat 72% 1st-rebook cancellation trap",
        ),
    }

    total_rev = clients["historical_spend_inr"].sum()
    total_clv = clients["expected_12m_cm_clv_inr"].sum()

    persona_summary = clients.groupby("commercial_persona", as_index=False).agg(
        client_count=("client_token", "count"),
        avg_visits=("total_visits", "mean"),
        avg_p_alive=("p_alive", "mean"),
        avg_post_gst_cm_pct=("avg_cm_pct", "mean"),
        avg_12m_cm_clv_inr=("expected_12m_cm_clv_inr", "mean"),
        total_historical_rev=("historical_spend_inr", "sum"),
        total_12m_cm_clv=("expected_12m_cm_clv_inr", "sum"),
    )
    persona_summary["client_share_pct"] = (
        100.0 * persona_summary["client_count"] / persona_summary["client_count"].sum()
    ).round(1)
    persona_summary["historical_rev_share_pct"] = (
        100.0 * persona_summary["total_historical_rev"] / max(total_rev, 1.0)
    ).round(1)
    persona_summary["projected_clv_share_pct"] = (
        100.0 * persona_summary["total_12m_cm_clv"] / max(total_clv, 1.0)
    ).round(1)
    persona_summary["max_discount_ceiling_pct"] = persona_summary["commercial_persona"].map(
        lambda p: discount_ceilings[p][0]
    )
    persona_summary["post_offer_cm_floor_pct"] = (
        persona_summary["avg_post_gst_cm_pct"] - persona_summary["max_discount_ceiling_pct"]
    ).round(1)
    persona_summary["commercial_playbook"] = persona_summary["commercial_persona"].map(
        lambda p: discount_ceilings[p][1]
    )

    persona_summary = (
        persona_summary[
            [
                "commercial_persona",
                "client_count",
                "client_share_pct",
                "avg_visits",
                "avg_p_alive",
                "avg_12m_cm_clv_inr",
                "historical_rev_share_pct",
                "projected_clv_share_pct",
                "max_discount_ceiling_pct",
                "post_offer_cm_floor_pct",
                "commercial_playbook",
            ]
        ]
        .round({"avg_visits": 1, "avg_p_alive": 2, "avg_12m_cm_clv_inr": 0})
        .sort_values("avg_12m_cm_clv_inr", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "bgnbd_params": {
            "r": round(bg_full.r, 3),
            "alpha": round(bg_full.alpha, 3),
            "a": round(bg_full.a, 3),
            "b": round(bg_full.b, 3),
        },
        "gamma_gamma_params": {
            "p": round(gg_full.p, 3),
            "q": round(gg_full.q, 3),
            "v": round(gg_full.v, 1),
        },
        "holdout_validation": holdout_metrics,
        "cluster_selection": cluster_selection_df,
        "stability_report": stability_report,
        "persona_summary": persona_summary,
        "client_scores": clients,
    }


if __name__ == "__main__":
    res = run_customer_segmentation_pipeline(Path("data/synthetic_twin"))
    print("=== BG/NBD PARAMETERS ===", res["bgnbd_params"])
    print("=== GAMMA-GAMMA PARAMETERS ===", res["gamma_gamma_params"])
    print("=== 90-DAY TEMPORAL HOLDOUT AUDIT ===", res["holdout_validation"])
    print("=== BOOTSTRAP ARI STABILITY ===", res["stability_report"])
    print("\n=== CLUSTER MODEL SELECTION (BIC & SILHOUETTE) ===")
    print(res["cluster_selection"].to_string(index=False))
    print("\n=== 5 COMMERCIAL PERSONAS & POST-GST DISCOUNT CEILINGS ===")
    print(res["persona_summary"].drop(columns=["commercial_playbook"]).to_string(index=False))
