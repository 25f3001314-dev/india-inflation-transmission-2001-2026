"""Stage 2 overview chart, Excel workbook and zips from stats/versus_summary.csv (no new numbers)."""
import os, sys, zipfile, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
O = OUTDIR + 'pairwise/'
S = pd.read_csv(O + 'stats/versus_summary.csv'); L = pd.read_csv(O + 'stats/versus_leadlag.csv'); M = pd.read_csv(O + 'stats/versus_monsoon_annual.csv')
COL = {'Reliable': GREEN, 'Weak / Uncertain': ORANGE, 'Unsupported / Incorrect': RED, 'Not Available': GRAY}
fig = plt.figure(figsize=(W, H)); header(fig, 'Fifteen versus comparisons: what holds and what does not', 'Peak correlation (x leading y, 0–24 months) with moving-block bootstrap 95% CI  |  grade after BH correction, bootstrap and rolling stability')
ax = fig.add_axes([0.33, 0.25, 0.45, 0.6]); n = len(S); yy = np.arange(n)[::-1]
for y0, (_, r) in zip(yy, S.iterrows()):
    c = COL.get(r.classification, GRAY)
    if r.classification == 'Not Available' or pd.isna(r.get('peak_r')):
        v = r.pearson_r if not pd.isna(r.pearson_r) else np.nan
        if not np.isnan(v): ax.plot(v, y0, 'o', color=c, ms=7)
        else: ax.text(0, y0, 'Not Available', ha='center', va='center', fontsize=9.5, color=GRAY, style='italic')
        continue
    ax.plot([r.boot_lo, r.boot_hi], [y0, y0], color=c, lw=2.2, alpha=.6); ax.plot(r.peak_r, y0, 'o', color=c, ms=7)
ax.axvline(0, color='#555', lw=.8); ax.set_xlim(-1, 1); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks(yy); ax.set_yticklabels(S.comparison, fontsize=10); ax.tick_params(axis='y', length=0)
import matplotlib.transforms as mt
tr = mt.blended_transform_factory(ax.transAxes, ax.transData)
ax.set_xlabel('Correlation (r)'); ax.grid(axis='x', color='#eee')
for y0, (_, r) in zip(yy, S.iterrows()):
    lag = '' if pd.isna(r.get('peak_lead_months')) else f"{int(r.peak_lead_months)} m"
    ax.text(1.04, y0, lag, transform=tr, fontsize=9.5, va='center', color='#555')
    ax.text(1.14, y0, r.classification, transform=tr, fontsize=10, va='center', color=COL.get(r.classification, GRAY), fontweight='bold')
ax.text(1.04, n - 0.3, 'Peak lead', transform=tr, fontsize=9, color='#666'); ax.text(1.14, n - 0.3, 'Grade', transform=tr, fontsize=9, color='#666')
cnt = S.classification.value_counts()
footer(fig, f"{cnt.get('Reliable',0)} Reliable (dollar index and reserves with the rupee), {cnt.get('Weak / Uncertain',0)} Weak, {cnt.get('Unsupported / Incorrect',0)} Unsupported, {cnt.get('Not Available',0)} Not Available. The rupee side of the chain is well supported; the Fed → FPI and food links are not.",
       'Source: own tests (code: versus.py). Monsoon row shows the annual correlation with next-year food inflation (n = 10; no CI shown). Association, not causation.')
save(fig, O + 'graphs/V00_versus_overview')
with pd.ExcelWriter(O + 'pairwise_tests.xlsx') as xw:
    pd.DataFrame({'Item': ['What this is', 'Grades', 'Not Available', 'Rule'], 'Note': ['Stage 2: the 15 versus comparisons from the case brief', 'Reliable / Weak / Uncertain / Unsupported / Incorrect / Not Available',
        'FPI debt, retail fuel prices, monthly fuel taxes, import prices: no data, nothing filled in', 'No missing value is estimated or interpolated; association is not causation']}).to_excel(xw, sheet_name='README', index=False)
    S.to_excel(xw, sheet_name='Summary', index=False); L.to_excel(xw, sheet_name='Lead_lag', index=False); M.to_excel(xw, sheet_name='Monsoon_annual', index=False)
print(cnt.to_dict())
