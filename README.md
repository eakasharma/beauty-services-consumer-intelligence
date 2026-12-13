# AI-Powered Consumer Intelligence & Business Growth Strategy for a Beauty Services Business

[![CI](https://github.com/eakasharma/beauty-services-consumer-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/eakasharma/beauty-services-consumer-intelligence/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/github/1492460609.svg)](https://doi.org/10.5281/zenodo.25085628)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Reports:** [Quarto Site](https://eakasharma.github.io/beauty-services-consumer-intelligence/) | **Archive:** [Zenodo DOI](https://doi.org/10.5281/zenodo.25085628)

Analytics, unit-economics modeling, and causal evaluation toolkit for urban Indian beauty salons. Built around India's post-22 September 2025 GST structure (5% without Input Tax Credit on salon services) and structured for compliance with the DPDP Act, 2023 and DPDP Rules, 2025.

## Privacy & Data Separation

To keep customer PII and proprietary financial ledgers out of version control, the repository separates raw local storage from anonymized public artifacts:

- `data/private_vault/` (`.gitignore`d): local POS exports, raw survey responses, GSTIN/P&L ledgers, and DPDP consent logs.
- `data/synthetic_twin/`: privacy-audited public Parquet tables (`privacy_fidelity_audit.json`, `exact_record_match_rate = 0.0`) enabling full reproduction of all pipelines and tests.

## 70-Day Pilot Impact Summary (`v2.0.0`)

Reproduced via `python -m salon_intel.pilot_evaluation` (`2026-10-01` to `2026-12-09`, completed paid appointments only):

| Metric | Baseline | Post-Pilot | Causal / Audit Result |
| :--- | :---: | :---: | :--- |
| Revenue per Open Day | Index `100.0` | Index `132.4` | **+31.9%** Panchang-controlled ITS (`p = 0.0`) |
| Net Post-GST Contribution Margin | Index `100.0` | Index `132.0` | **+32.0%** net of bundle discounts & WhatsApp fees |
| Completed 60d Repeat Rate (`n=360`) | `14.4%` | `28.9%` | **+14.5 pp** CUPED (`29.8%` var. cut; Bayesian `P(T>C) = 99.9%`) |
| Off-Peak Chair Utilization | `16.1%` | `27.2%` | **+11.2 pp** across Mon/Wed/Thu 11 AM-4 PM |
| 1st-Rebook Cancellation Rate | `68.8%` | `34.8%` | **-34.0 pp** after 48h/24h WhatsApp confirmation SOP |
| Realized CSAT & Wait-Time ABSA | `4.44 / 5.0` | `4.51 / 5.0` | **+0.07** CSAT; wait-time complaints **-7.2 pp** |

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/salon_intel/schemas.py` | Pandera validation schemas for catalog, POS invoices, and hourly chair capacity |
| `src/salon_intel/gst_unit_economics.py` | Pre/post-Sep 2025 GST margin drag and Contribution Margin per Available Chair-Hour (CM-PACH) |
| `src/salon_intel/diagnostic_pipeline.py` | DuckDB diagnostic aggregations and Base-100 confidential indexing |
| `src/salon_intel/pricing_research.py` | Cochran FPC sample sizing, Van Westendorp + NMS, Gabor-Granger, and hypothetical-bias calibration |
| `src/salon_intel/absa_hinglish.py` | Clause-level English/Hinglish aspect sentiment classifier with Cohen's kappa audit |
| `src/salon_intel/competitor_intel.py` | 2-3 km catchment price-parity index, GBP trust velocity, and at-home substitution scoring |
| `src/salon_intel/segmentation_clv.py` | Bayesian BG/NBD + Gamma-Gamma CLV, 90-day holdout checks, and Bootstrap ARI clustering |
| `src/salon_intel/forecast_panchang.py` | Rolling-origin daily demand forecasting (MASE) with Hindu wedding *muhurat* & festival regressors |
| `src/salon_intel/basket_kulczynski.py` | Market basket rules ranked by Kulczynski, imbalance ratio, and post-GST contribution margin |
| `src/salon_intel/copilot_sql.py` | Read-only DuckDB SQL query router behind a DML/PII firewall with a 30-query test suite |
| `src/salon_intel/growth_simulator.py` | Fixed-cost EBITDA operating leverage bridge, Guiltinan mixed bundling, and RICE matrix |
| `src/salon_intel/causal_eval.py` | Sample-size power checks, CUPED variance reduction, Bayesian lift, and Panchang-controlled ITS |
| `src/salon_intel/pilot_evaluation.py` | 70-day before-and-after 6-KPI causal audit and ABSA complaint shift analysis |
| `src/salon_intel/privacy_audit.py` | Distributional fidelity (Wasserstein/JSD) and DCR privacy checks |
| `app/streamlit_app.py` | 5-tab Streamlit dashboard |
| `reports/` | Quarto analysis reports covering diagnostics, pricing, competition, CLV, strategy, and impact |
| `docs/` | C4 architecture diagrams, ADRs, model card, dataset datasheet, DPDP templates, and pilot log |

## Setup & Usage

```bash
git clone https://github.com/eakasharma/beauty-services-consumer-intelligence.git
cd beauty-services-consumer-intelligence
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]" scikit-learn streamlit
```

Run linter, tests, and post-pilot audit:

```bash
ruff check src tests app
pytest -v
python -m salon_intel.pilot_evaluation
```

Launch the local dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Documentation & Governance

- [C4 Architecture](docs/architecture/c4_architecture.md) and [ADRs](docs/architecture/adrs/ADR_001_to_004.md)
- [Dataset Datasheet](docs/architecture/datasheet_salon_dataset.md) and [Segmentation Model Card](docs/architecture/model_card_segmentation_clv.md)
- [DPDP Rule 3 Consent Notice](docs/compliance/dpdp_rule3_consent_notice.md), [Pre-Registered Experiment Charter](docs/compliance/pre_registered_experiment_charter.md), and [Pilot Execution Log](docs/verification/pilot_execution_log.md)

## License

Code is licensed under MIT. Reports and documentation are licensed under CC-BY-4.0. See `CITATION.cff` for citation metadata.
