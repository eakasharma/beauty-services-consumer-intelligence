# AI-Powered Consumer Intelligence & Business Growth Strategy for a Beauty Services Business

[![CI](https://github.com/eakasharma/beauty-services-consumer-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/eakasharma/beauty-services-consumer-intelligence/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/github/1492460609.svg)](https://doi.org/10.5281/zenodo.25085628)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Reports:** [Quarto Site](https://eakasharma.github.io/beauty-services-consumer-intelligence/) | **Interactive App:** [Streamlit Dashboard](https://beauty-services-consumer-intelligence.streamlit.app) | **Archival Record:** [Zenodo DOI](https://doi.org/10.5281/zenodo.25085628)

Analytics, unit-economics modeling, and decision-support toolkit for urban Indian beauty salons. Built around India's post-22 September 2025 GST structure (5% without Input Tax Credit on salon services) and designed for compliance with the DPDP Act, 2023 and DPDP Rules, 2025.

## Privacy & Data Separation

To keep real client records and family business financials out of version control, the repository separates local operations from reproducible public artifacts:

- `data/private_vault/` (`.gitignore`d): encrypted local POS exports, raw survey responses, and DPDP consent records.
- `data/synthetic_twin/`: synthetic transactional, pricing, review, and competitor tables audited via Wasserstein distance, Jensen-Shannon distance, and Distance to Closest Record (`privacy_fidelity_audit.json`).

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/salon_intel/schemas.py` | Pandera validation schemas for catalog, POS invoices, and hourly chair capacity |
| `src/salon_intel/gst_unit_economics.py` | Pre/post-Sep 2025 GST margin drag and Contribution Margin per Available Chair-Hour (CM-PACH) |
| `src/salon_intel/diagnostic_pipeline.py` | Synthetic dataset generator and DuckDB diagnostic aggregations |
| `src/salon_intel/pricing_research.py` | Cochran FPC sample sizing, Van Westendorp + NMS, Gabor-Granger, and hypothetical-bias calibration |
| `src/salon_intel/absa_hinglish.py` | Clause-level English/Hinglish aspect sentiment classifier with Cohen's kappa audit |
| `src/salon_intel/competitor_intel.py` | 2-3 km catchment price-parity index, GBP trust velocity, and at-home substitution scoring |
| `src/salon_intel/segmentation_clv.py` | Bayesian BG/NBD + Gamma-Gamma CLV, 90-day holdout checks, and Bootstrap ARI clustering |
| `src/salon_intel/forecast_panchang.py` | Rolling-origin daily demand forecasting (MASE) with Hindu wedding muhurat & festival regressors |
| `src/salon_intel/basket_kulczynski.py` | Market basket rules ranked by Kulczynski, imbalance ratio, and post-GST contribution margin |
| `src/salon_intel/copilot_sql.py` | Read-only DuckDB SQL query router behind a DML/PII firewall with a 30-query test suite |
| `src/salon_intel/growth_simulator.py` | Fixed-cost EBITDA operating leverage bridge, Guiltinan mixed bundling, and RICE matrix |
| `src/salon_intel/causal_eval.py` | Sample-size power checks, CUPED variance reduction, Bayesian lift, and Panchang-controlled ITS |
| `src/salon_intel/privacy_audit.py` | Synthetic twin fidelity and DCR re-identification risk audit |
| `app/streamlit_app.py` | Interactive Streamlit dashboard running on `data/synthetic_twin/` |
| `reports/` | Quarto analysis reports covering diagnostics, pricing, competition, CLV, strategy, and impact |
| `docs/` | C4 architecture diagrams, ADRs, model card, dataset datasheet, and DPDP consent templates |

## Setup & Usage

```bash
git clone [https://github.com/eakasharma/beauty-services-consumer-intelligence.git](https://github.com/eakasharma/beauty-services-consumer-intelligence.git)
cd beauty-services-consumer-intelligence
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]" scikit-learn streamlit
```

Run tests and linter:

```bash
ruff check src tests app
pytest -v
```

Launch the local dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Documentation & Governance

- C4 Architecture and ADRs
- Dataset Datasheet and Segmentation Model Card
- DPDP Rule 3 Consent Notice and Pre-Registered Experiment Charter

## License

Code is licensed under MIT. Reports and documentation are licensed under CC-BY-4.0. See `CITATION.cff` for citation metadata.
