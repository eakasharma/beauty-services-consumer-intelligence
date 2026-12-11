# System Architecture Specification (Simon Brown's C4 Model)

## Level 1: System Context Diagram

```mermaid
flowchart LR
    Owner["Salon Owner / Strategist"] -->|Reviews SOPs & Queries Copilot| Sys["Salon Consumer Intelligence Platform"]
    Reviewer["Global Recruiter / Academic Reviewer"] -->|Explores Live App, Quarto Site & Zenodo DOI| Pub["Public Portfolio Layer"]
    POS["Local Salon POS & Surveys"] -->|DPDP Rule 3 Consented Ingestion| Vault["Encrypted Private Vault"]
    Vault -->|SDV + DCR Privacy Firewall| Sys
    Sys --> Pub
```

## Level 2: Container Diagram

```mermaid
flowchart TB
    subgraph PrivateBoundary["Private Local Vault (.gitignored - DPDP Rule 6)"]
        RawPOS[("Raw POS & Consent Ledger")]
    end

    subgraph CoreEngine["B.Tech Python & DuckDB Analytical Engine"]
        Pandera["Pandera Schema Contracts"]
        Duck[("DuckDB Analytical Engine")]
        Models["CLV / Panchang Forecast / Kulczynski / Hinglish ABSA"]
        Copilot["Pydantic Deterministic SQL Copilot"]
    end

    subgraph PublicProof["Global Portfolio Channels"]
        Twin[("DPDP-Safe Synthetic Twin Parquet")]
        Quarto["Quarto Executive Monograph & Strategy Deck"]
        App["Streamlit Copilot & EBITDA Simulator"]
        CI["GitHub Actions pytest + 30-Query Golden Eval"]
    end

    RawPOS -.->|Local Only| Pandera
    Twin --> Pandera
    Pandera --> Duck
    Duck --> Models
    Duck --> Copilot
    Models --> Quarto
    Copilot --> App
    CoreEngine --> CI
```