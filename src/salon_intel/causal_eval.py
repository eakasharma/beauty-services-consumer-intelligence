"""Power analysis, CUPED variance reduction, Bayesian lift, and ITS evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge


def wilson_ci_95(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Compute exact Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def compute_two_proportion_power_and_n(
    p0: float = 0.30,
    p1: float = 0.38,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, float | int]:
    """Compute exact required sample size (50/50 split) and Cohen's h for a two-proportion test."""
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(target_power))
    p_bar = 0.5 * (p0 + p1)
    se_pooled = math.sqrt(2.0 * p_bar * (1.0 - p_bar))
    se_unpooled = math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    n_per_arm = math.ceil(((z_alpha * se_pooled + z_beta * se_unpooled) ** 2) / ((p1 - p0) ** 2))
    cohens_h = 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p0))

    return {
        "p0": p0,
        "p1": p1,
        "cohens_h": round(cohens_h, 4),
        "n_per_arm_80pct_power": int(n_per_arm),
        "total_n_80pct_power": int(2 * n_per_arm),
    }


def evaluate_power_vs_bayesian_matrix(
    p0: float = 0.30,
    p1: float = 0.38,
    arm_sizes: list[int] | None = None,
    prior_alpha: float = 3.0,
    prior_beta: float = 7.0,
    n_mc: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Reproduce the SMB Power Trap vs. Bayesian Decision Certainty table."""
    if arm_sizes is None:
        arm_sizes = [50, 100, 150, 200, 300, 500]
    rng = np.random.default_rng(seed)
    z_alpha = float(norm.ppf(0.975))
    z_beta = float(norm.ppf(0.80))

    rows = []
    for n in arm_sizes:
        c_succ = round(n * p0)
        t_succ = round(n * p1)
        p_c = c_succ / n
        p_t = t_succ / n
        p_pool = (c_succ + t_succ) / (2.0 * n)

        se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (2.0 / n))
        se_unpool = math.sqrt((p0 * (1.0 - p0) + p1 * (1.0 - p1)) / n)
        z_stat = (p_t - p_c) / max(se_pool, 1e-9)
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))

        power = float(norm.cdf(((p1 - p0) - z_alpha * se_pool) / max(se_unpool, 1e-9)))
        mde_80 = (z_alpha + z_beta) * math.sqrt(2.0 * p0 * (1.0 - p0) / n)

        draws_c = rng.beta(prior_alpha + c_succ, prior_beta + (n - c_succ), size=n_mc)
        draws_t = rng.beta(prior_alpha + t_succ, prior_beta + (n - t_succ), size=n_mc)
        lift = draws_t - draws_c

        prob_pos = float((lift > 0.0).mean())
        prob_ge_3pp = float((lift >= 0.03).mean())
        cri_low, cri_high = np.percentile(lift * 100.0, [2.5, 97.5])
        exp_loss_pp = float(np.maximum(0.0, draws_c - draws_t).mean() * 100.0)

        rows.append(
            {
                "n_per_arm": n,
                "total_n": 2 * n,
                "mde_80_pp": round(mde_80 * 100.0, 1),
                "freq_power_pct": round(power * 100.0, 1),
                "freq_p_value": round(p_val, 4),
                "wilson_c_ci95": wilson_ci_95(c_succ, n),
                "wilson_t_ci95": wilson_ci_95(t_succ, n),
                "bayes_prob_t_gt_c_pct": round(prob_pos * 100.0, 1),
                "bayes_prob_lift_ge_3pp_pct": round(prob_ge_3pp * 100.0, 1),
                "bayes_cri95_low_pp": round(float(cri_low), 1),
                "bayes_cri95_high_pp": round(float(cri_high), 1),
                "expected_loss_pp": round(exp_loss_pp, 2),
            }
        )
    return pd.DataFrame(rows)


def apply_cuped_adjustment(
    y_post: np.ndarray,
    x_pre: np.ndarray,
    is_treatment: np.ndarray,
) -> dict[str, float]:
    """Compute CUPED-adjusted treatment effect, variance reduction %, and p-value.

    Formula: Y_cuped = Y - theta * (X - mean(X)), where theta = Cov(Y, X) / Var(X).
    """
    y = np.asarray(y_post, dtype=float)
    x = np.asarray(x_pre, dtype=float)
    t_mask = np.asarray(is_treatment, dtype=bool)
    c_mask = ~t_mask

    var_x = float(np.var(x, ddof=1))
    cov_yx = float(np.cov(y, x, ddof=1)[0, 1]) if var_x > 1e-12 else 0.0
    theta = cov_yx / var_x if var_x > 1e-12 else 0.0

    y_cuped = y - theta * (x - float(np.mean(x)))

    def _diff_se_p(vals: np.ndarray) -> tuple[float, float, float]:
        m_t = float(vals[t_mask].mean())
        m_c = float(vals[c_mask].mean())
        se = math.sqrt(
            float(np.var(vals[t_mask], ddof=1)) / t_mask.sum()
            + float(np.var(vals[c_mask], ddof=1)) / c_mask.sum()
        )
        z = (m_t - m_c) / max(se, 1e-12)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
        return (m_t - m_c, se, p)

    raw_diff, raw_se, raw_p = _diff_se_p(y)
    cuped_diff, cuped_se, cuped_p = _diff_se_p(y_cuped)

    var_reduction_pct = (1.0 - (cuped_se**2) / max(raw_se**2, 1e-12)) * 100.0
    corr_rho = float(np.corrcoef(y, x)[0, 1]) if var_x > 1e-12 else 0.0

    return {
        "n_treatment": int(t_mask.sum()),
        "n_control": int(c_mask.sum()),
        "pre_post_correlation_rho": round(corr_rho, 3),
        "cuped_theta": round(theta, 4),
        "raw_lift": round(raw_diff, 4),
        "raw_se": round(raw_se, 4),
        "raw_p_value": round(raw_p, 4),
        "cuped_lift": round(cuped_diff, 4),
        "cuped_se": round(cuped_se, 4),
        "cuped_p_value": round(cuped_p, 4),
        "variance_reduction_pct": round(var_reduction_pct, 1),
    }


def evaluate_panchang_controlled_its(
    daily_df: pd.DataFrame,
    pilot_start_date: str,
    target_col: str = "completed_visits",
) -> dict[str, float]:
    """Estimate store-wide causal lift via Panchang-controlled Structural Counterfactual (ITS).

    Fits pre-pilot structural dynamics on day-of-week, weekly off-days, and Hindu Panchang
    wedding/festival regressors, then contrasts actual post-pilot performance against the
    predicted counterfactual trajectory.
    """
    df = daily_df.copy()
    pilot_dt = pd.Timestamp(pilot_start_date)
    pre = df[df["date"] < pilot_dt].copy()
    post = df[df["date"] >= pilot_dt].copy()

    if len(pre) < 60 or len(post) < 14:
        raise ValueError("Require at least 60 pre-pilot days and 14 post-pilot days.")

    feature_cols = [
        "is_weekly_off",
        "is_weekend",
        "is_friday",
        "sin_annual",
        "cos_annual",
        "is_panchang_muhurat",
        "festival_7d_ramp",
    ]
    model = Ridge(alpha=2.0)
    model.fit(pre[feature_cols], pre[target_col].to_numpy(dtype=float))

    pre_pred = np.where(
        pre["is_weekly_off"] == 1.0, 0.0, np.maximum(0.0, model.predict(pre[feature_cols]))
    )
    pre_resid_sd = float(np.std(pre[target_col].to_numpy(dtype=float) - pre_pred, ddof=1))

    post_cf = np.where(
        post["is_weekly_off"] == 1.0, 0.0, np.maximum(0.0, model.predict(post[feature_cols]))
    )
    post_actual = post[target_col].to_numpy(dtype=float)

    open_post = post["is_weekly_off"].to_numpy() == 0.0
    n_open_post = int(open_post.sum())
    daily_lift = post_actual[open_post] - post_cf[open_post]
    avg_daily_lift = float(daily_lift.mean())
    cum_lift = float(daily_lift.sum())
    cf_mean = float(post_cf[open_post].mean())
    rel_lift_pct = (avg_daily_lift / max(cf_mean, 1e-6)) * 100.0

    se_daily = pre_resid_sd / math.sqrt(max(n_open_post, 1))
    z_stat = avg_daily_lift / max(se_daily, 1e-9)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))

    return {
        "pre_pilot_days": len(pre),
        "post_pilot_open_days": n_open_post,
        "counterfactual_avg_daily": round(cf_mean, 2),
        "actual_avg_daily": round(float(post_actual[open_post].mean()), 2),
        "avg_daily_causal_lift": round(avg_daily_lift, 2),
        "relative_causal_lift_pct": round(rel_lift_pct, 1),
        "cumulative_incremental_units": round(cum_lift, 1),
        "ci95_low_daily": round(avg_daily_lift - 1.96 * se_daily, 2),
        "ci95_high_daily": round(avg_daily_lift + 1.96 * se_daily, 2),
        "its_p_value": round(p_val, 4),
    }


def simulate_cuped_retention_pilot(n_per_arm: int = 180, seed: int = 42) -> dict[str, float]:
    """Simulate a realistic 60-day stratified SMB retention holdout with CUPED & Bayesian audit."""
    rng = np.random.default_rng(seed)
    n_total = 2 * n_per_arm
    is_t = np.array([False] * n_per_arm + [True] * n_per_arm)
    x_pre = rng.normal(loc=2.0, scale=1.0, size=n_total)
    latent = (
        -0.85
        + 1.15 * (x_pre - 2.0)
        + np.where(is_t, 0.42, 0.0)
        + rng.normal(0.0, 0.75, size=n_total)
    )
    y_post = (latent > 0.0).astype(float)
    return apply_cuped_adjustment(y_post, x_pre, is_t)


if __name__ == "__main__":
    print("=== 1. EXACT SAMPLE SIZE FOR 30% -> 38% (+8 PP) LIFT ===")
    print(compute_two_proportion_power_and_n())

    print("\n=== 2. SMB POWER TRAP VS. BAYESIAN DECISION CERTAINTY ===")
    print(
        evaluate_power_vs_bayesian_matrix()
        .drop(columns=["wilson_c_ci95", "wilson_t_ci95"])
        .to_string(index=False)
    )

    print("\n=== 3. CUPED STRATIFIED HOLDOUT SIMULATION (n=180/arm) ===")
    print(simulate_cuped_retention_pilot(n_per_arm=180))
