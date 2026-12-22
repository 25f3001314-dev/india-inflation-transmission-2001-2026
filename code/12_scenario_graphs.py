"""Stage 5 graphs and Excel from scenarios/stats (no new numbers)."""
import os, sys, zipfile, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
O = OUTDIR + 'scenarios/'; G = O + 'graphs/'
R = pd.read_csv(O + 'stats/scenario_totals.csv'); P = pd.read_csv(O + 'stats/scenario_parts.csv'); H = [3, 6, 12, 24]
SRC = ('Joint-model parts: joint local projection (2001-2026), CI from its HAC covariance. Food: 36.75% weight (CPI base 2024, MoSPI) × 5 pp for 12 months (arithmetic, assumption). FPI: stage-1 LP 2019-2025 (to 12 m). '
       'Monsoon: stage-1 annual regression (next-year CPI only). Parts from different models added as independent. Association, not causation.')
fig = plt.figure(figsize=(W, H_ := 7.5)); header(fig, 'Scenarios A–F: change in India CPI inflation after 3, 6, 12 and 24 months', 'Point estimate with 95% CI (pp)  |  dark bar = CI excludes zero, light bar = CI includes zero, grey text = not estimable')
gs = fig.add_gridspec(2, 3, left=0.06, right=0.98, top=0.82, bottom=0.25, hspace=0.6, wspace=0.28)
short = {'A': 'A: oil +10%, rupee −2%, food +5%', 'B': 'B: US Fed +1 pp', 'C': 'C: FPI outflow ₹50,000 cr', 'D': 'D: reserves −10%', 'E': 'E: monsoon failure + food shock', 'F': 'F: all adverse together'}
for i, k in enumerate('ABCDEF'):
    ax = fig.add_subplot(gs[i // 3, i % 3]); g = R[R.scenario == k].set_index('h')
    for j, h in enumerate(H):
        e, lo, hi = g.loc[h, ['effect', 'lo', 'hi']]
        if np.isnan(e): ax.text(j, 0, 'n/a', ha='center', va='bottom', color=GRAY, fontsize=9); continue
        sig = lo * hi > 0 or (lo == hi and e != 0); ax.bar(j, e, color=NAVY if sig else '#a9bdd6', width=.6)
        if hi > lo: ax.errorbar(j, e, yerr=[[e - lo], [hi - e]], color='#333', capsize=3, lw=1)
        star = '*' if isinstance(g.loc[h, 'missing_parts'], str) and k in 'EF' else ''
        ax.text(j, max(e, hi if hi > lo else e) + 0.08, f'{e:+.2f}{star}', ha='center', va='bottom', fontsize=8.5)
    ax.axhline(0, color='#555', lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([f'{h} m' for h in H]); ax.set_title(short[k], loc='left', fontsize=10.5)
    ax.set_ylim(min(-1.9, R.lo.min() - .3), max(3.6, R.hi.max() + .4)); ax.tick_params(labelsize=9)
a = R.set_index(['scenario', 'h'])
footer(fig, 'Food is the only large effect: about +1.8 pp while food prices keep rising (A, E). Oil +10%: +0.19 pp at 12 m (Weak). Fed +1 pp: −0.58 pp at 12 m (Weak). FPI, reserves, monsoon: CI includes zero. * = a part is Not Available.', SRC)
save(fig, G + 'S01_scenarios_A_to_F')
# decomposition A and F
fig = plt.figure(figsize=(W, 7.5)); header(fig, 'What drives Scenario A and Scenario F, part by part', 'Contribution of each shock (pp of CPI inflation); black dot = total with 95% CI')
cols = {'Brent +10%': NAVY, 'Rupee 2% weaker': BLUE, 'Fed +1 pp': RED, 'Reserves −10%': '#8e6bbf', 'Domestic food +5 pp (12 m)': ORANGE, 'FPI outflow ₹50,000 cr': GREEN, 'Monsoon 90% of LPA': GRAY}
gs = fig.add_gridspec(1, 2, left=0.06, right=0.78, top=0.82, bottom=0.25, wspace=0.25)
for i, k in enumerate('AF'):
    ax = fig.add_subplot(gs[0, i]); g = P[P.scenario == k]
    for j, h in enumerate(H):
        pos = neg = 0
        for _, r in g[g.h == h].iterrows():
            if np.isnan(r.effect) or r.effect == 0: continue
            if r.effect > 0: ax.bar(j, r.effect, bottom=pos, color=cols[r.part], width=.6); pos += r.effect
            else: ax.bar(j, r.effect, bottom=neg, color=cols[r.part], width=.6); neg += r.effect
        t = a.loc[(k, h)]; ax.errorbar(j, t.effect, yerr=[[t.effect - t.lo], [t.hi - t.effect]], fmt='o', color='#111', capsize=3, ms=5, zorder=4)
    ax.axhline(0, color='#555', lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([f'{h} m' for h in H]); ax.set_title(short[k], loc='left', fontsize=11); ax.set_ylabel('pp' if i == 0 else '')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=n_) for n_, c in cols.items()], frameon=False, fontsize=9.5, loc='upper left', bbox_to_anchor=(0.80, 0.80))
footer(fig, 'In both scenarios the food shock dominates the first year. After 12 months the totals are close to zero and their CIs cross zero: in this data the Fed rise lowers Indian CPI a year later (Weak), so it offsets the other shocks in F.', SRC)
save(fig, G + 'S02_scenario_A_F_decomposition')
with pd.ExcelWriter(O + 'scenarios.xlsx') as xw:
    pd.DataFrame({'Shock': ['Brent', 'Rupee', 'Domestic food', 'US Fed rate', 'FPI equity', 'Forex reserves', 'Monsoon'],
                  'Size used': ['+10% (y/y growth +10 pp)', '2% weaker (USD/INR y/y +2 pp)', 'prices +5% once: food inflation +5 pp for 12 months', '+1 pp (12-month change)', '₹50,000 crore outflow in one month (June 2022: −₹50,203 cr)', '−10 pp y/y (2022 low: −17.6%)', '90% of LPA (10 pp below normal)'],
                  'Method': ['joint LP', 'joint LP', 'CPI weight 36.75% (2024 base, arithmetic); 2012 base 45.86% gives 2.29 pp', 'joint LP', 'single-factor LP, 2019-2025', 'joint LP', 'annual regression']}).to_excel(xw, sheet_name='Shock_sizes', index=False)
    R.to_excel(xw, sheet_name='Scenario_totals', index=False); P.to_excel(xw, sheet_name='Scenario_parts', index=False)
    pd.read_csv(O + 'stats/scenario_totals_w2012.csv').to_excel(xw, sheet_name='Totals_2012_weight', index=False)
print('ok')
