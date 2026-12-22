# Imported Inflation: How US Monetary Policy Reaches India's Prices (2022–2026)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/25f3001314-dev/india-inflation-transmission-2001-2026/blob/main/notebook.ipynb)

A unified mathematical and econometric investigation prepared by **Team Chankya (IIT Madras)** for the **Arthat 6.0 Case Study Competition, IIM Kashipur**. Team: Ashutosh Shri Mishra (Team Leader), Purnendu Shukla, Shubharup Ganguly.


## The question

Does a US Federal Reserve rate change reach Indian consumer prices through capital flows and the exchange rate (Fed → dollar → FPI flows → rupee → import prices → India CPI)? And what should the RBI and the Government of India do about the 2026 inflation shock, compared with 2022?

## What we found

- **The Fed has no measurable effect on India's CPI.** The US Fed rate's link to India CPI is graded *Unsupported*: no horizon is significant after multiple-testing correction. The dollar → rupee link holds, but the rupee → CPI link is not significant, so the full chain cannot be measured (`outputs/stats/factor_summary.csv`, `outputs/pairwise/`).
- **Food drives Indian inflation.** A typical move in domestic food inflation goes with +1.77 pp on headline CPI (graded *Reliable*, correlation 0.77); food was 54% of CPI inflation in late 2026 against 50% in June 2022 (`outputs/policy/stats/seesaw_factors.csv`).
- **2026 is a food and oil shock; 2022 was oil plus broad demand.** Non-food inflation is about 4.4% now against 6.5% in June 2022, so a rate hike does little for 2026 prices.
- **Recommended package:** hold the repo at 6.00% (+25 bp only if core inflation and expectations rise); food supply measures first; sell dollars only by rule and stop at 9 months of import cover ($77.7 bn above that floor); keep the ₹30,000 crore fuel-tax room for a crude spike above $110. In an adverse year CPI falls from 7.45% to 6.38%, a city family gets about ₹302 a month back, and growth gives up 0.16 pp (`outputs/policy/`).

Association is not causation: RBI raises the repo when inflation is already high, so our own data cannot separate the repo effect from that reverse link; repo effects use the RBI's QPM figures.

## How to run

```bash
pip install -r requirements.txt
python code/run_all.py
```

The full run takes about 1–2 minutes on a laptop and rewrites everything in `outputs/` and `data/clean/`. Intermediate files go to `build/` (not committed). The last step, `19_cross_check.py`, recomputes 39 headline numbers a second way and prints `ALL MATCH: True` when they agree.

Or open `notebook.ipynb` in Google Colab with the badge above.

## Folder map

| Folder | What is in it |
|---|---|
| `data/raw/` | every source series as transcribed, one CSV each |
| `data/clean/` | the monthly, quarterly and annual panels the models use |
| `data/sources.csv` | source, link, dates and status for each variable |
| `code/` | the pipeline, numbered in run order (below) |
| `outputs/` | all tables (CSV, Excel) and graphs (PNG, SVG) |
| `presentation/` | the final deck, `Chankya_IIT Madras.pptx` and `.pdf` |
| `notebook.ipynb` | runs the pipeline and shows the key tables and graphs |

## Pipeline

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 00 | `00_export_raw.py` | writes each transcribed series to `data/raw/` | `data/raw/*.csv` |
| 01 | `01_build_monthly.py` | builds the cleaned monthly dataset | `data/clean/india_macro_monthly_clean.csv` |
| 02 | `02_audit_and_panels.py` | duplicate, gap and CPI-consistency checks; monthly, quarterly, annual panels | `outputs/audit/`, `data/clean/india_*_panel.csv` |
| 03 | `03_local_projections_base.py` | base local projections (Jordà 2005) used for the policy path | `build/work/lp_base.pkl` |
| 04 | `04_factor_tests.py` | one test per factor: correlation, lag profile 0–24 months, 95% CI, grade | `outputs/stats/factor_summary.csv`, `outputs/graphs/F*.png` |
| 05 | `05_overview_graphs.py` | CPI history and data availability | `outputs/graphs/G01*, A01*` |
| 06 | `06_policy_path.py` | simulated CPI path under the shock and the policy mix | `outputs/stats/policy_path_simulation.csv` |
| 07–08 | `07_pairwise_tests.py`, `08_pairwise_summary.py` | 15 paired comparisons (Fed vs repo, dollar vs rupee, …) | `outputs/pairwise/` |
| 09–10 | `09_unified_model.py`, `10_unified_graphs.py` | joint model: local projections, VAR, ridge/lasso, Shapley R², break tests, out-of-sample | `outputs/unified/` |
| 11–12 | `11_scenarios.py`, `12_scenario_graphs.py` | scenarios A–F at 3, 6, 12, 24 months | `outputs/scenarios/` |
| 13–15 | `13_repo_lever.py`, `14_policy_optimiser.py`, `15_policy_graphs.py` | policy levers, 60 combinations, packages | `outputs/policy/` |
| 16 | `16_seesaw.py` | effect of a typical move in each factor (the seesaw slide) | `outputs/policy/stats/seesaw_factors.csv` |
| 17 | `17_export_tables.py` | sources, data gaps, policy workbook | `outputs/policy/policy_optimisation.xlsx` |
| 18 | `18_household_and_reserves.py` | household, reserve and fuel arithmetic shown on the deck | `household_impact.csv`, `rbi_groups.csv` |
| 19 | `19_cross_check.py` | recomputes 39 headline numbers independently | `outputs/policy/stats/cross_check.csv` |

Helpers: `config.py` (paths), `style.py` (chart style), `stats_tools.py` (shared tests), `src_*.py` (transcribed source series).

## Methods in brief

Pearson and Spearman correlation with effective sample size, lead-lag profiles, Granger tests, bootstrap confidence intervals, Benjamini–Hochberg correction, local projections with HAC (Newey–West) errors, VAR impulse responses, ridge and lasso, Shapley R², structural-break tests and out-of-sample forecasts. Evidence grades: *Reliable* (significant at three or more horizons after correction, expected sign), *Weak*, *Unsupported*.

## Limits

- Not Available, left empty and never estimated: FPI debt flows, retail fuel prices, import price index, employment, monthly fiscal deficit; monsoon 2023 missing. See `data/README.md` and `outputs/policy/stats/data_gaps.csv`.
- India CPI joins three definitions (2001–2017, 2018–2025, 2026).
- Food-measure relief (halving a 5 pp food shock) is an assumption; fuel and household figures are arithmetic on stated inputs.
- Case figures from the competition brief are labelled as case data in the deck and are not part of this pipeline.
- The deck itself was laid out separately; the numbers on it come from `outputs/`.

## Cite

See `CITATION.cff`. Code: MIT licence. Data: the terms of each source in `data/sources.csv`.
