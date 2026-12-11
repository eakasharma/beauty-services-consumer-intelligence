# Model Card: Probabilistic Salon CLV & Behavioral Segmentation Engine (v1.0)

*Structured per Mitchell et al. (2019), "Model Cards for Model Reporting."*

1. **Model Details:**
   - **Developer:** Eaka Sharma (Eaka Sharma)
   - **Architecture:** Two-stage pipeline combining (a) Bayesian MAP + Laplace Posterior BG/NBD repeat-purchase modeling with Gamma-Gamma monetary shrinkage (Fader, Hardie & Lee, 2005; optional `pymc-marketing` NUTS backend), and (b) standardized K-Means++ / Gaussian Mixture behavioral clustering.
   - **License:** MIT (code) / CC-BY-4.0 (documentation).

2. **Intended Use:**
   - **Primary Use:** Segmenting consented beauty salon clients into five commercial lifecycle personas (*Premium-Service, Regular High-Frequency, Price-Sensitive, Occasional/At-Risk, New Customers*) to guide off-peak bundling, WhatsApp retention reminders, and membership design.
   - **Explicitly Out-of-Scope Uses:** Automated individualized surge pricing, discriminatory pricing based on protected attributes, credit scoring, or automated exclusion of walk-in clients.

3. **Factors:**
   - Performance varies across visit tenure (clients with $x=0$ rely on the population Gamma-Gamma prior), seasonal bridal-only buyers, and cash walk-ins whose phone numbers are unlogged.

4. **Metrics:**
   - **CLV Calibration:** 90-day temporal holdout Visit MAE, Aggregate Visit Bias %, and Aggregate Revenue Bias %.
   - **Posterior Honesty:** 95% credible interval width around expected 12-month CLV.
   - **Clustering Stability:** BIC, Silhouette Score, and 100-iteration Bootstrap Adjusted Rand Index (ARI).

5. **Evaluation Data:**
   - Evaluated on a strict 90-day out-of-time holdout split (Months 10–12) on `data/synthetic_twin/pos_transactions.parquet` (public) and locally inside `data/private_vault/` (private client deployment).

6. **Training Data:**
   - Months 1–9 completed service invoices (zero cancelled/no-show rows; zero PII fields; DPDP Rule 3 consented in local vault).

7. **Quantitative Analyses:**
   - Disaggregated persona-level reporting compares historical revenue share against forward-looking 12-month post-GST contribution CLV share and enforces positive post-offer contribution margin floors (`>=30%`) across all five personas.

8. **Ethical Considerations:**
   - Zero demographic proxies (caste, religion, age, marital status, or postal code) enter model features. All public artifacts run strictly on a DCR-audited synthetic twin in alignment with India's DPDP Act, 2023 and DPDP Rules, 2025.

9. **Caveats & Recommendations:**
   - BG/NBD assumes continuous-time stationary purchasing between churn events; sharp Hindu wedding *muhurat* bursts are handled separately by Deliverable 5's Panchang-aware demand forecaster. Re-fit quarterly as new cohort visits accrue.