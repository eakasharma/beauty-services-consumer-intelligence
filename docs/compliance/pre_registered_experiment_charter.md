# Pre-Registered Commercial Experiment Charter (Git-Locked Prior to Pilot Day 1)

- **Engagement:** AI-Powered Consumer Intelligence & Business Growth Strategy (Indian Beauty Services)
- **Lead Investigator:** Eaka Sharma | **Pre-Registration Status:** Locked before live pilot launch
- **Primary Hypothesis (H1):** Deploying automated 48h/24h WhatsApp Business appointment confirmations and checkout 2nd-visit rebooking SOPs will increase **60-day completed repeat booking rates** relative to a stratified randomized control holdout.
- **Secondary Hypotheses (H2–H4):**
  - *H2:* Tue–Thu 11 AM–4 PM Guiltinan mixed bundles (*Color+Olaplex*, *Facial+De-Tan*) will lift off-peak chair utilization by ≥+6 pp without eroding weekend peak revenue.
  - *H3:* Completed Average Transaction Value (ATV) will expand ≥+5% net of promotional discounts.
  - *H4:* Post-offer Net Contribution Margin (post-22 Sep 2025 5% GST no-ITC) will remain strictly positive across all treatment cohorts.
- **North-Star Accounting Rule:** Strictly count **completed paid appointments**; unconfirmed future calendar bookings are excluded to defeat the 72% first-rebook cancellation artifact.
- **Statistical Decision Protocol:**
  - *Tier 1 (Client Holdout):* Stratified by CLV tier; evaluated via **CUPED** (covariate: prior 90-day completed visits) + **Bayesian Beta-Binomial** (`Beta(3,7)` prior). Ship decision threshold: $P(p_T > p_C) \ge 90\%$ AND Expected Downside Loss $\le 0.25\text{ pp}$.
  - *Tier 2 (Store-Wide):* Panchang-controlled Interrupted Time Series / BSTS controlling for day-of-week, weekly off-day, and Hindu wedding *muhurat* dates.
- **Stop-Loss Guardrail:** Halt any pricing or bundle variant immediately if weekly realized CSAT drops >0.3 points or net contribution margin declines >3 pp vs. baseline.