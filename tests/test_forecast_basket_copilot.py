"""Unit tests for forecasting MASE, Kulczynski rules, and SQL router."""

from pathlib import Path

from salon_intel.basket_kulczynski import (
    classify_bundle_verdict,
    compute_kulczynski_pair_metrics,
    mine_profit_weighted_bundles,
)
from salon_intel.copilot_sql import run_golden_copilot_eval, validate_read_only_sql
from salon_intel.diagnostic_pipeline import generate_calibrated_synthetic_twin
from salon_intel.forecast_panchang import run_rolling_origin_forecast_benchmark


def test_panchang_forecast_mase_handles_zero_off_days(tmp_path: Path):
    """Verify rolling-origin MASE is finite on SMB data with Tuesday off-days and beats naive."""
    generate_calibrated_synthetic_twin(tmp_path, seed=42, n_clients=450)
    res = run_rolling_origin_forecast_benchmark(tmp_path, n_folds=4, horizon_days=14)
    tbl = res["benchmark_table"].set_index("model_name")

    assert tbl.loc["Panchang_Aware_Ridge", "mape_status"] == "Undefined (Zero-Booking Off-Days)"
    assert (
        tbl.loc["Panchang_Aware_Ridge", "mase_weekly"] < tbl.loc["Seasonal_Naive_7d", "mase_weekly"]
    )
    assert res["muhurat_standardized_effect"] > 0.0


def test_kulczynski_defeats_threading_prevalence_trap(tmp_path: Path):
    """Verify exact Kulczynski/IR math rejects Threading trap and promotes Color->Olaplex hero bundle."""
    trap = compute_kulczynski_pair_metrics(n_baskets=2000, count_a=400, count_b=1200, count_ab=260)
    assert trap["confidence"] == 0.65
    assert trap["imbalance_ratio"] == 0.597
    assert classify_bundle_verdict(
        trap["lift"], trap["kulczynski"], trap["imbalance_ratio"], 79.0
    ).startswith("Reject")

    generate_calibrated_synthetic_twin(tmp_path, seed=42, n_clients=500)
    bundles = mine_profit_weighted_bundles(tmp_path)

    hero = bundles[
        (bundles["antecedent_id"] == "SRV_004") & (bundles["consequent_id"] == "SRV_008")
    ]
    assert not hero.empty
    assert hero.iloc[0]["commercial_verdict"] == "Priority Hero Bundle"

    facial_detan = bundles[
        (bundles["antecedent_id"] == "SRV_002") & (bundles["consequent_id"] == "SRV_009")
    ]
    assert not facial_detan.empty
    assert facial_detan.iloc[0]["commercial_verdict"] == "Approve (Complementary Bundle)"

    threading_rules = bundles[bundles["consequent_id"] == "SRV_007"]
    assert not threading_rules.empty
    assert threading_rules["commercial_verdict"].str.startswith("Reject").all()


def test_copilot_30_query_golden_eval_and_sql_firewall(tmp_path: Path):
    """Verify 100% (30/30) pass rate across deterministic arithmetic and adversarial security tests."""
    generate_calibrated_synthetic_twin(tmp_path, seed=42, n_clients=450)
    ok_drop, _ = validate_read_only_sql("SELECT * FROM tx; DROP TABLE tx;")
    assert ok_drop is False

    eval_res = run_golden_copilot_eval(tmp_path)
    assert eval_res["total_queries"] == 30
    assert eval_res["passed_queries"] == 30
    assert eval_res["pass_rate_pct"] == 100.0
