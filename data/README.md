# Data

- **raw/**: every source series, exactly as transcribed from its source, one CSV per series (`period, value`). These files are written by `code/00_export_raw.py` from the `code/src_*.py` modules, which are the single place the values are typed in. Nothing is interpolated; a missing value stays empty.
- **clean/**: the panels the models use, written by `code/01_build_monthly.py` and `code/02_audit_and_panels.py`:
  - `india_monthly_panel.csv`, `india_quarterly_panel.csv`, `india_annual_panel.csv`
  - `india_macro_monthly_clean.csv` (the first cleaned monthly file)
- **sources.csv**: one row per variable: source, link (FRED series page where there is one), first and last date, number of observations, status and use terms.

India CPI is spliced from three definitions (OECD CPI-IW based to 2017, RBI CPI-Combined base 2012 to 2025, MoSPI base 2024 in 2026); see `outputs/audit/cpi_consistency.csv`.

Not Available in this study (left empty, never estimated): FPI debt flows, retail fuel prices, import price index, employment (PLFS), monthly fiscal deficit. Monsoon 2023 is missing. M3 ends in 2018, industrial production in January 2023, FPI equity covers April 2019 to June 2025.
