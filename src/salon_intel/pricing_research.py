"""Cochran FPC sampling, Van Westendorp/NMS, and Gabor-Granger pricing curves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

NMS_PROB_MAP: dict[int, float] = {5: 0.70, 4: 0.50, 3: 0.30, 2: 0.10, 1: 0.00}


class PricingSurveySchema(pa.DataFrameModel):
    """Pandera contract for DPDP-safe Van Westendorp + NMS survey responses."""

    respondent_token: Series[str] = pa.Field(str_matches=r"^(SYN|LCL)_RESP_\d{5}$")
    service_id: Series[str] = pa.Field(str_matches=r"^SRV_\d{3}$")
    is_specialty_service: Series[bool] = pa.Field(nullable=False)
    last_price_paid_inr: Series[float] = pa.Field(gt=0.0)
    too_cheap_inr: Series[float] = pa.Field(gt=0.0)
    cheap_inr: Series[float] = pa.Field(gt=0.0)
    expensive_inr: Series[float] = pa.Field(gt=0.0)
    too_expensive_inr: Series[float] = pa.Field(gt=0.0)
    nms_intent_at_cheap: Series[int] = pa.Field(isin=[1, 2, 3, 4, 5])
    nms_intent_at_expensive: Series[int] = pa.Field(isin=[1, 2, 3, 4, 5])

    class Config:
        strict = True
        coerce = True


@dataclass(frozen=True)
class SampleSizePlan:
    """Output of Cochran FPC sample-sizing calculation."""

    population_n: int
    margin_of_error: float
    confidence_z: float
    required_valid_completes: int
    gross_completes_after_discard: int
    invites_required: int
    requires_in_salon_capture: bool


def calculate_cochran_fpc(
    population_n: int,
    margin_of_error: float = 0.07,
    confidence_z: float = 1.96,
    p: float = 0.50,
    invalid_order_discard_rate: float = 0.10,
    response_rate: float = 0.30,
) -> SampleSizePlan:
    """Compute Cochran FPC required valid completes, gross completes, and invites."""
    n0 = (confidence_z**2) * p * (1.0 - p) / (margin_of_error**2)
    n_fpc = math.ceil(n0 / (1.0 + (n0 - 1.0) / population_n))
    gross = math.ceil(n_fpc / (1.0 - invalid_order_discard_rate))
    invites = math.ceil(gross / response_rate)
    return SampleSizePlan(
        population_n=population_n,
        margin_of_error=margin_of_error,
        confidence_z=confidence_z,
        required_valid_completes=n_fpc,
        gross_completes_after_discard=gross,
        invites_required=invites,
        requires_in_salon_capture=invites > population_n,
    )


def filter_valid_psm_responses(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Validate schema and drop respondents with irrational/out-of-order price thresholds."""
    validated = PricingSurveySchema.validate(df).copy()
    valid_mask = (
        (validated["too_cheap_inr"] < validated["cheap_inr"])
        & (validated["cheap_inr"] < validated["expensive_inr"])
        & (validated["expensive_inr"] < validated["too_expensive_inr"])
    )
    discard_rate = float(1.0 - valid_mask.mean())
    return validated[valid_mask].reset_index(drop=True), discard_rate


def _first_crossing(grid: np.ndarray, curve_a: np.ndarray, curve_b: np.ndarray) -> float:
    """Find linear-interpolated intersection between two monotonic curves on a price grid."""
    diff = curve_a - curve_b
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        idx = int(np.argmin(np.abs(diff)))
        return float(grid[idx])
    i = int(sign_changes[0])
    x0, x1 = grid[i], grid[i + 1]
    y0, y1 = diff[i], diff[i + 1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def analyze_van_westendorp_nms(
    survey_df: pd.DataFrame,
    service_id: str,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Run Van Westendorp PSM + NMS Revenue Optimization + Hypothetical-Bias Calibration."""
    clean_df, discard_rate = filter_valid_psm_responses(survey_df)
    sub = clean_df[clean_df["service_id"] == service_id].copy()
    if sub.empty:
        raise ValueError(f"No valid survey responses for {service_id}")

    is_specialty = bool(sub["is_specialty_service"].iloc[0])
    bias_divisor = 1.28 if is_specialty else 1.21

    p_min = float(sub["too_cheap_inr"].min())
    p_max = float(sub["too_expensive_inr"].max())
    grid = np.linspace(p_min, p_max, 250)

    def _compute_points(frame: pd.DataFrame) -> dict[str, float]:
        tc = frame["too_cheap_inr"].to_numpy()
        ch = frame["cheap_inr"].to_numpy()
        ex = frame["expensive_inr"].to_numpy()
        te = frame["too_expensive_inr"].to_numpy()

        cdf_too_cheap = np.array([(tc >= p).mean() for p in grid])
        cdf_not_cheap = np.array([(ch < p).mean() for p in grid])
        cdf_not_expensive = np.array([(ex > p).mean() for p in grid])
        cdf_too_expensive = np.array([(te <= p).mean() for p in grid])

        pmc = _first_crossing(grid, cdf_too_cheap, cdf_not_cheap)
        pme = _first_crossing(grid, cdf_too_expensive, cdf_not_expensive)
        opp = _first_crossing(grid, cdf_too_cheap, cdf_too_expensive)
        idp = _first_crossing(grid, cdf_not_cheap, cdf_not_expensive)

        prob_cheap = frame["nms_intent_at_cheap"].map(NMS_PROB_MAP).to_numpy()
        prob_exp = frame["nms_intent_at_expensive"].map(NMS_PROB_MAP).to_numpy()

        n_resp = len(frame)
        reach = np.zeros_like(grid)
        for j, p in enumerate(grid):
            probs = np.zeros(n_resp)
            m1 = (p > tc) & (p <= ch)
            probs[m1] = prob_cheap[m1] * (p - tc[m1]) / np.maximum(ch[m1] - tc[m1], 1e-6)
            m2 = (p > ch) & (p <= ex)
            probs[m2] = prob_cheap[m2] + (prob_exp[m2] - prob_cheap[m2]) * (
                (p - ch[m2]) / np.maximum(ex[m2] - ch[m2], 1e-6)
            )
            m3 = (p > ex) & (p < te)
            probs[m3] = prob_exp[m3] * (te[m3] - p) / np.maximum(te[m3] - ex[m3], 1e-6)
            reach[j] = probs.mean()

        expected_rev = grid * reach
        nms_opt_trial_price = float(grid[int(np.argmax(reach))])
        nms_opt_rev_price = float(grid[int(np.argmax(expected_rev))])
        return {
            "pmc_inr": pmc,
            "pme_inr": pme,
            "opp_inr": opp,
            "idp_inr": idp,
            "nms_opt_trial_inr": nms_opt_trial_price,
            "nms_opt_revenue_inr": nms_opt_rev_price,
        }

    point_est = _compute_points(sub)

    rng = np.random.default_rng(seed)
    boot_opp, boot_nms_rev = [], []
    n_rows = len(sub)
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n_rows, size=n_rows)
        res = _compute_points(sub.iloc[sample_idx])
        boot_opp.append(res["opp_inr"])
        boot_nms_rev.append(res["nms_opt_revenue_inr"])

    opp_ci_low, opp_ci_high = np.percentile(boot_opp, [2.5, 97.5])
    nms_ci_low, nms_ci_high = np.percentile(boot_nms_rev, [2.5, 97.5])

    return {
        "valid_n": int(n_rows),
        "discard_rate_pct": round(discard_rate * 100.0, 2),
        "anchor_last_paid_median_inr": round(float(sub["last_price_paid_inr"].median()), 0),
        "pmc_inr": round(point_est["pmc_inr"], 0),
        "opp_raw_inr": round(point_est["opp_inr"], 0),
        "opp_ci95_low_inr": round(float(opp_ci_low), 0),
        "opp_ci95_high_inr": round(float(opp_ci_high), 0),
        "idp_raw_inr": round(point_est["idp_inr"], 0),
        "pme_inr": round(point_est["pme_inr"], 0),
        "nms_opt_trial_raw_inr": round(point_est["nms_opt_trial_inr"], 0),
        "nms_opt_revenue_raw_inr": round(point_est["nms_opt_revenue_inr"], 0),
        "nms_opt_revenue_ci95_low_inr": round(float(nms_ci_low), 0),
        "nms_opt_revenue_ci95_high_inr": round(float(nms_ci_high), 0),
        "bias_calibration_divisor": bias_divisor,
        "calibrated_opp_inr": round(point_est["opp_inr"] / bias_divisor, 0),
        "calibrated_nms_revenue_opt_inr": round(point_est["nms_opt_revenue_inr"] / bias_divisor, 0),
    }


def evaluate_gabor_granger_ladder(
    price_points_inr: list[float],
    stated_buy_rates: list[float],
    consumable_cost_post_gst_inr: float,
    stylist_commission_rate: float,
    is_specialty: bool = False,
) -> pd.DataFrame:
    """Model local demand elasticity and post-GST contribution across Gabor-Granger price points.

    Applies hypothetical-bias calibration (1/1.21 or 1/1.28) to stated purchase rates
    to prevent overestimating demand at higher price tiers.
    """
    bias_divisor = 1.28 if is_specialty else 1.21
    rows = []
    for idx, (price, raw_prob) in enumerate(zip(price_points_inr, stated_buy_rates)):
        cal_prob = min(1.0, max(0.0, raw_prob / bias_divisor))
        unit_cm = price - consumable_cost_post_gst_inr - (price * stylist_commission_rate)
        exp_rev_per_100 = 100.0 * cal_prob * price
        exp_cm_per_100 = 100.0 * cal_prob * unit_cm

        arc_elasticity = np.nan
        if idx > 0:
            p_prev = price_points_inr[idx - 1]
            q_prev = max(stated_buy_rates[idx - 1] / bias_divisor, 1e-6)
            dq = (cal_prob - q_prev) / ((cal_prob + q_prev) / 2.0)
            dp = (price - p_prev) / ((price + p_prev) / 2.0)
            arc_elasticity = round(dq / dp, 2) if dp != 0 else np.nan

        rows.append(
            {
                "price_point_inr": price,
                "stated_buy_pct": round(raw_prob * 100.0, 1),
                "calibrated_buy_pct": round(cal_prob * 100.0, 1),
                "unit_post_gst_cm_inr": round(unit_cm, 2),
                "expected_revenue_per_100_clients_inr": round(exp_rev_per_100, 0),
                "expected_cm_per_100_clients_inr": round(exp_cm_per_100, 0),
                "arc_price_elasticity": arc_elasticity,
            }
        )
    return pd.DataFrame(rows)


def generate_synthetic_pricing_survey(
    output_path: Path, n_respondents: int = 180, seed: int = 42
) -> pd.DataFrame:
    """Generate DPDP-safe synthetic Van Westendorp + NMS dataset (~9% invalid-order noise)."""
    rng = np.random.default_rng(seed)
    service_specs = [
        ("SRV_002", False, 2200.0, 1450.0, 2150.0, 2900.0, 3550.0, 260.0),
        ("SRV_004", True, 4500.0, 3200.0, 4450.0, 6100.0, 7400.0, 520.0),
        ("SRV_005", True, 5500.0, 4100.0, 5600.0, 7600.0, 9100.0, 650.0),
    ]
    rows = []
    token_id = 1
    for srv_id, is_spec, anchor, tc_mu, ch_mu, ex_mu, te_mu, sd in service_specs:
        for _ in range(n_respondents):
            corrupt = rng.random() < 0.08
            tc = max(200.0, round(rng.normal(tc_mu, sd), -1))
            ch = max(tc + 150.0, round(rng.normal(ch_mu, sd), -1))
            ex = max(ch + 200.0, round(rng.normal(ex_mu, sd), -1))
            te = max(ex + 200.0, round(rng.normal(te_mu, sd), -1))
            if corrupt:
                ch, ex = ex + 100.0, ch - 100.0

            rows.append(
                {
                    "respondent_token": f"SYN_RESP_{token_id:05d}",
                    "service_id": srv_id,
                    "is_specialty_service": is_spec,
                    "last_price_paid_inr": max(500.0, round(rng.normal(anchor, sd * 0.4), -1)),
                    "too_cheap_inr": tc,
                    "cheap_inr": ch,
                    "expensive_inr": ex,
                    "too_expensive_inr": te,
                    "nms_intent_at_cheap": int(rng.choice([3, 4, 5], p=[0.20, 0.45, 0.35])),
                    "nms_intent_at_expensive": int(
                        rng.choice([1, 2, 3, 4], p=[0.25, 0.40, 0.25, 0.10])
                    ),
                }
            )
            token_id += 1

    df = PricingSurveySchema.validate(pd.DataFrame(rows))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df
