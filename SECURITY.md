# Security & DPDP Data Privacy Policy

## Privacy Boundary
This repository strictly enforces India's **Digital Personal Data Protection (DPDP) Act, 2023** and **DPDP Rules, 2025**. Real customer PII, phone numbers, GSTINs, and raw INR financial ledgers are excluded via `.gitignore` and verified in GitHub Actions CI. All public pipelines execute strictly on an audited synthetic twin (`data/synthetic_twin/`).

## Reporting a Vulnerability
If you identify a SQL-firewall bypass, dependency vulnerability, or accidental data exposure, please open a private GitHub Security Advisory rather than a public issue.