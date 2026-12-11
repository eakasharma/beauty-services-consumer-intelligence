"""Association rule mining using Kulczynski, imbalance ratio, and unit margin."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import pandas as pd

from salon_intel.gst_unit_economics import (
    TaxRegimeConfig,
    compute_service_unit_economics,
)
from salon_intel.schemas import PosTransactionsSchema


def compute_kulczynski_pair_metrics(
    n_baskets: int,
    count_a: int,
    count_b: int,
    count_ab: int,
) -> dict[str, float]:
    """Compute exact Support, Confidence P(B|A), Lift, Kulczynski, and Imbalance Ratio."""
    supp_a = count_a / n_baskets
    supp_b = count_b / n_baskets
    supp_ab = count_ab / n_baskets

    conf_a_to_b = count_ab / max(count_a, 1)
    conf_b_to_a = count_ab / max(count_b, 1)
    lift = conf_a_to_b / max(supp_b, 1e-9)
    kulc = 0.5 * (conf_a_to_b + conf_b_to_a)
    denom_ir = supp_a + supp_b - supp_ab
    imbalance_ratio = abs(supp_a - supp_b) / max(denom_ir, 1e-9)

    return {
        "support": round(supp_ab, 4),
        "confidence": round(conf_a_to_b, 3),
        "lift": round(lift, 2),
        "kulczynski": round(kulc, 3),
        "imbalance_ratio": round(imbalance_ratio, 3),
    }


def classify_bundle_verdict(
    lift: float,
    kulczynski: float,
    imbalance_ratio: float,
    post_gst_margin_b_inr: float,
) -> str:
    """Assign commercial governance verdict defeating high-prevalence, low-margin traps."""
    if lift < 1.0 or kulczynski < 0.20:
        return "Reject (Negative/Weak Affinity)"
    if post_gst_margin_b_inr < 200.0 or (imbalance_ratio >= 0.45 and lift < 1.35):
        return "Reject (Prevalence/Low-Margin Trap)"
    if lift >= 2.5 and kulczynski >= 0.35 and post_gst_margin_b_inr >= 900.0:
        return "Priority Hero Bundle"
    if lift >= 1.5 and kulczynski >= 0.30 and post_gst_margin_b_inr >= 400.0:
        return "Approve (Complementary Bundle)"
    return "Monitor / Secondary"


def mine_profit_weighted_bundles(
    data_dir: Path,
    min_pair_count: int = 10,
    regime: TaxRegimeConfig | None = None,
) -> pd.DataFrame:
    regime = regime or TaxRegimeConfig()
    """Mine directed service rules (A -> B) ranked by post-GST expected incremental margin."""
    tx = PosTransactionsSchema.validate(pd.read_parquet(data_dir / "pos_transactions.parquet"))
    catalog = pd.read_parquet(data_dir / "service_catalog.parquet")
    econ = compute_service_unit_economics(catalog, regime=regime).set_index("service_id")

    comp = tx[tx["booking_status"] == "completed"][["invoice_id", "service_id"]].drop_duplicates()
    baskets = comp.groupby("invoice_id")["service_id"].apply(set)
    n_baskets = len(baskets)

    item_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}

    for items in baskets:
        for item in items:
            item_counts[item] = item_counts.get(item, 0) + 1
        if len(items) >= 2:
            for a, b in permutations(sorted(items), 2):
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    rows = []
    for (srv_a, srv_b), cnt_ab in pair_counts.items():
        if cnt_ab < min_pair_count:
            continue
        metrics = compute_kulczynski_pair_metrics(
            n_baskets=n_baskets,
            count_a=item_counts[srv_a],
            count_b=item_counts[srv_b],
            count_ab=cnt_ab,
        )
        margin_b = float(econ.loc[srv_b, "cm_current_inr"])
        exp_inc_cm = round(metrics["confidence"] * margin_b, 2)
        verdict = classify_bundle_verdict(
            lift=metrics["lift"],
            kulczynski=metrics["kulczynski"],
            imbalance_ratio=metrics["imbalance_ratio"],
            post_gst_margin_b_inr=margin_b,
        )
        rows.append(
            {
                "antecedent_id": srv_a,
                "antecedent_name": str(econ.loc[srv_a, "service_name"]),
                "consequent_id": srv_b,
                "consequent_name": str(econ.loc[srv_b, "service_name"]),
                "co_occurrences": cnt_ab,
                **metrics,
                "post_gst_margin_b_inr": round(margin_b, 2),
                "expected_incremental_cm_inr": exp_inc_cm,
                "commercial_verdict": verdict,
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values(["expected_incremental_cm_inr", "kulczynski"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return df


if __name__ == "__main__":
    out_dir = Path("data/synthetic_twin")
    bundles = mine_profit_weighted_bundles(out_dir)
    bundles.to_parquet(out_dir / "market_basket_rules.parquet", index=False)
    print("=== KULCZYNSKI + POST-GST CM MARKET BASKET ENGINE ===")
    print(
        bundles[
            [
                "antecedent_name",
                "consequent_name",
                "confidence",
                "lift",
                "kulczynski",
                "imbalance_ratio",
                "post_gst_margin_b_inr",
                "expected_incremental_cm_inr",
                "commercial_verdict",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )
