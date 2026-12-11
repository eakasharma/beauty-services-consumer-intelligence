# Datasheet for Datasets: Indian Urban Salon POS & Capacity Diagnostic Dataset

1. **Motivation:** Created by Eaka Sharma to power a dual-domain B.Tech CSE & Business Management consumer intelligence study for an urban Indian beauty salon while maintaining strict compliance with India's DPDP Act, 2023 and DPDP Rules, 2025.
2. **Composition:** Three relational Parquet tables (`service_catalog`, `pos_transactions`, `capacity_schedule`) capturing 12 months of anonymized service transactions, SAC/HSN tax attributes, booking completion/cancellation states, acquisition channels, CSAT scores, and hourly chair availability.
3. **Collection & Privacy Separation:**
   - *Private Vault:* Real salon records collected under standalone bilingual DPDP Rule 3 consent notices; stored locally with access logging (Rule 6) and never committed to version control.
   - *Public Synthetic Twin:* Generated via calibrated parametric / Synthetic Data Vault (SDV) pipelines audited with Wasserstein distance, Jensen-Shannon distance, and Distance to Closest Record (DCR) to confirm zero individual memorization.
4. **Preprocessing & Validation:** All ingestion passes strict declarative Pandera contracts (`ServiceCatalogSchema`, `PosTransactionsSchema`, `CapacityScheduleSchema`) enforcing zero revenue on cancelled/no-show rows and valid SAC codes (`999721`, `999722`, `999723`).
5. **Known Missingness & Bias Risks:** Cash walk-ins without phone registration may understate repeat-visit attribution; voluntary CSAT responses (~40% capture rate) exhibit non-response bias toward extreme positive/negative experiences.
6. **Prohibited Uses:** Must not be used for automated discriminatory pricing, credit scoring, or re-identification attempts.