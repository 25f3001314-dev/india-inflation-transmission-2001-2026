"""Stage 3-4 graphs + Excel from build/work/unified.pkl (numbers come only from 09_unified_model.py)."""
import os, sys, pickle, numpy as np, pandas as pd, zipfile
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import matplotlib.dates as mdates
O = OUTDIR + 'unified/'; G = O + 'graphs/'
U = pickle.load(open(WORKDIR + 'unified.pkl', 'rb')); F = U['F']; SC = U['SC']; LP = U['LP']
COL = {'Reliable': GREEN, 'Weak / Uncertain': ORANGE, 'Unsupported / Incorrect': RED}
ts = lambda idx: idx.to_timestamp()
SRC = 'Joint local projection: CPI(t+h) − CPI(t−1) on all 7 factors at t, 2 CPI lags, HAC SE; monthly 2001-06 to 2026-09 (n ≈ 290). CPI: OECD (CPI-IW based) to 2017, RBI CPI-C 2018-2025, MOSPI base-2024 in 2026. Association, not causation.'
# U01 standardized contribution (main)
S = SC.sort_values('std_beta_12m'); l12 = LP[LP.h == 12].set_index('factor')
fig = plt.figure(figsize=(W, H)); header(fig, 'Unified model: standardized effect of each factor on India CPI, 12 months ahead', 'Standardized β (effect of a 1-SD move, in SDs of the 12-month CPI change) with 95% CI  |  all factors estimated together')
ax = fig.add_axes([0.21, 0.25, 0.36, 0.58]); yy = np.arange(len(S))
for i, (_, r) in enumerate(S.iterrows()):
    sc = l12.loc[r.factor, 'sd_x'] / l12.loc[r.factor, 'sd_dy']; c = COL[r.reliability]
    ax.plot([r.ci_lo_12m * sc, r.ci_hi_12m * sc], [i, i], color=c, lw=2.2, alpha=.55); ax.plot(r.std_beta_12m, i, 'o', color=c, ms=9)
ax.axvline(0, color='#555', lw=.8); ax.set_yticks(yy); ax.set_yticklabels(S.name, fontsize=10.5); ax.set_xlabel('Standardized β (12 months)'); ax.grid(axis='x', color='#eee')
import matplotlib.transforms as mt; tr = mt.blended_transform_factory(ax.transAxes, ax.transData)
hd = [(1.04, '1-SD move → CPI'), (1.33, 'Share of R²'), (1.55, 'Grade'), (1.88, 'Control capacity')]
for x, t in hd: ax.text(x, len(S) - 0.35, t, transform=tr, fontsize=9, color='#666')
for i, (_, r) in enumerate(S.iterrows()):
    ax.text(1.04, i, f'{r.one_sd_effect_pp_12m:+.2f} pp', transform=tr, fontsize=10, va='center')
    ax.text(1.33, i, f'{r.shapley_share:.0%}', transform=tr, fontsize=10, va='center')
    ax.text(1.55, i, r.reliability.split(' /')[0], transform=tr, fontsize=10, va='center', color=COL[r.reliability], fontweight='bold')
    ax.text(1.88, i, r.control_capacity.split(' (')[0], transform=tr, fontsize=10, va='center', color='#333')
footer(fig, f'Together the 7 factors raise the explained share of the 12-month CPI change from {U["r2_ctrl"]:.0%} (CPI’s own history) to {U["r2_full"]:.0%}. Only Brent and the Fed rate are even weakly significant; the repo sign reflects RBI reacting to inflation. Domestic food is left out because it is part of CPI itself.',
       SRC + ' Share of R² = Shapley (LMG) split of the factors’ added R². Control capacity is a judgement about who sets the instrument, not an estimate.')
save(fig, G + 'U01_unified_standardized_effects')
# U02 actual vs predicted
OOS = U['OOS']; act = U['act']; pin = U['pred_in']; OS = U['OSUM']
fig = plt.figure(figsize=(W, H)); header(fig, 'Actual India CPI versus model-predicted CPI (12 months ahead)', 'In-sample fit and expanding-window out-of-sample forecasts (from 2012), compared with a simple benchmark using only CPI’s own history (AR)')
ax = fig.add_axes([0.06, 0.25, 0.62, 0.58]); t_in = (pin.index + 12)
ax.plot(ts(t_in), act.values, color='#111', lw=1.8, label='Actual CPI inflation'); ax.plot(ts(t_in), pin.values, color=LIGHT, lw=1.4, label='Unified model, in-sample')
ot = pd.PeriodIndex(OOS.target); ax.plot(ts(ot), OOS.model, color=BLUE, lw=1.4, label='Unified model, out-of-sample'); ax.plot(ts(ot), OOS.ar, color=ORANGE, lw=1.2, ls='--', label='AR benchmark, out-of-sample')
ax.set_ylabel('% y/y'); ax.legend(frameon=False, fontsize=9.5, loc='upper right'); ax.axhline(4, color=GRAY, lw=.6, ls=':')
a4 = fig.add_axes([0.72, 0.25, 0.26, 0.58]); a4.axis('off'); y0 = .98
for k, v in [('Out-of-sample forecasts', f'{OS["n"]} (targets 2013–2026)'), ('RMSE, unified model', f'{OS["rmse_model"]:.2f} pp'), ('RMSE, AR benchmark', f'{OS["rmse_ar"]:.2f} pp'), ('RMSE, no-change forecast', f'{OS["rmse_rw"]:.2f} pp'),
             ('Diebold-Mariano vs AR', f'stat {OS["dm_vs_ar"]:+.2f}, p {OS["p_vs_ar"]:.2f}'), ('In-sample R² (12-m change)', f'{U["r2_full"]:.2f} (AR only {U["r2_ctrl"]:.2f})'), ('Lasso (time-series CV)', 'drops all 7 factors'), ('Verdict', 'Model does not beat AR')]:
    a4.text(0, y0, k, fontsize=9.5, color='#666', transform=a4.transAxes, va='top'); a4.text(0, y0 - .045, v, fontsize=11, color='#111', fontweight='bold' if k == 'Verdict' else 'normal', transform=a4.transAxes, va='top'); y0 -= .11
footer(fig, f'The factors explain past CPI moves in-sample, but they do not forecast better than CPI’s own history: out-of-sample RMSE {OS["rmse_model"]:.2f} vs {OS["rmse_ar"]:.2f} pp (difference not significant, p {OS["p_vs_ar"]:.2f}). Use the model to explain, not to forecast.',
       SRC + ' Forecast at origin t uses only data whose 12-month outcome was known at t.')
save(fig, G + 'U02_actual_vs_predicted_cpi')
# U03 unified index contributions
CON = U['CON']; cols = list(F); pal = [NAVY, GREEN, BLUE, ORANGE, RED, GRAY, '#8e6bbf']
fig = plt.figure(figsize=(W, H)); header(fig, 'Unified Inflation Impact Index: what each factor adds to the next 12 months', 'Contribution = joint-model β × (factor − its average), pp of 12-month CPI change; black line = sum (the index)')
ax = fig.add_axes([0.06, 0.25, 0.75, 0.58]); t = ts(CON.index); pos = np.zeros(len(CON)); neg = np.zeros(len(CON))
for c, col in zip(cols, pal):
    v = CON[c].values; p = np.where(v > 0, v, 0); n_ = np.where(v < 0, v, 0)
    ax.bar(t, p, bottom=pos, width=25, color=col, lw=0, label=F[c]); ax.bar(t, n_, bottom=neg, width=25, color=col, lw=0); pos += p; neg += n_
ax.plot(t, CON.unified_index, color='#111', lw=1.4, label='Unified index (sum)'); ax.axhline(0, color='#555', lw=.8); ax.set_ylabel('pp of 12-month CPI change')
ax.legend(frameon=False, fontsize=8.5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
last = CON.iloc[-1]; top = last[cols].abs().sort_values(ascending=False).index[:2]
footer(fig, f'Latest month ({CON.index[-1]}): index {last.unified_index:+.2f} pp, led by {F[top[0]].split(" (")[0]} ({last[top[0]]:+.2f}) and {F[top[1]].split(" (")[0]} ({last[top[1]]:+.2f}). Most bars are small and their βs are weak, so read the index as a direction, not a forecast.',
       SRC + ' Per-unit idea: each factor is scaled by its own typical move (β × deviation), so rupees, percent and percentage points become comparable pp of CPI.')
save(fig, G + 'U03_unified_inflation_impact_index')
# U04 marginal effects by horizon
fig = plt.figure(figsize=(W, H)); header(fig, 'Marginal effect of each factor at 3, 6, 12 and 24 months (joint model)', 'β per unit of the factor with 95% CI; dark dot = significant after BH correction across horizons')
gs = fig.add_gridspec(2, 4, left=0.06, right=0.98, top=0.82, bottom=0.25, hspace=0.55, wspace=0.35)
for i, c in enumerate(cols):
    ax = fig.add_subplot(gs[i // 4, i % 4]); g = LP[LP.factor == c]
    ax.fill_between(g.h, g.lo, g.hi, color=BLUE, alpha=.15, lw=0); ax.plot(g.h, g.beta, color=BLUE, lw=1.6)
    s = g.q_bh < 0.05; ax.scatter(g.h[s], g.beta[s], color=NAVY, s=30, zorder=3); ax.scatter(g.h[~s], g.beta[~s], facecolor='white', edgecolor=BLUE, s=22, zorder=3)
    ax.axhline(0, color='#555', lw=.8); ax.set_xticks([3, 6, 12, 24]); ax.set_title(F[c], loc='left', fontsize=9.5); ax.tick_params(labelsize=8.5)
    gr = SC.set_index('factor').reliability[c]; ax.text(0.02, 0.04, gr.split(' /')[0], transform=ax.transAxes, fontsize=8.5, color=COL[gr], fontweight='bold')
ax = fig.add_subplot(gs[1, 3]); ax.axis('off'); ax.text(0, .9, 'x-axis: months ahead\ny-axis: pp change in CPI\ninflation per 1 unit\n(1 pp, or 1% y/y)', fontsize=9.5, color='#555', va='top', transform=ax.transAxes)
footer(fig, 'No factor has a stable, significant effect across horizons. The repo effect turns positive by 24 months (significant), the opposite of policy theory, because RBI raises rates when inflation is already high (reverse causality).', SRC)
save(fig, G + 'U04_marginal_effects_by_horizon')
# U05 VAR IRF
IRF = U['IRF']; NM = {'brent_yoy': 'Brent (% y/y)', 'global_food_yoy': 'Global food (% y/y)', 'usdinr_yoy': 'USD/INR (% y/y)', 'repo_d12': 'RBI repo (12-m change)'}
fig = plt.figure(figsize=(W, H)); header(fig, 'VAR impulse responses: how India CPI reacts to a one-standard-deviation shock', f'5-variable VAR (Brent, global food, USD/INR, repo, CPI), lag {U["p_aic"]} by AIC, Cholesky order as listed, 95% Monte Carlo bands, 0–24 months')
gs = fig.add_gridspec(1, 4, left=0.06, right=0.98, top=0.8, bottom=0.27, wspace=0.3)
for i, (c, nm) in enumerate(NM.items()):
    ax = fig.add_subplot(gs[0, i]); g = IRF[IRF.shock == c]
    ax.fill_between(g.h, g.lo, g.hi, color=BLUE, alpha=.15, lw=0); ax.plot(g.h, g.irf, color=BLUE, lw=1.8); ax.axhline(0, color='#555', lw=.8)
    ax.set_title(f'Shock: {nm}\n(1 SD = {g.shock_sd.iloc[0]:.2f})', loc='left', fontsize=10); ax.set_xlabel('Months after shock'); ax.set_ylabel('CPI inflation (pp)' if i == 0 else '')
pk = IRF.loc[IRF.groupby('shock').irf.apply(lambda s: s.abs().idxmax())]
txt = ', '.join(f'{NM[r.shock].split(" (")[0]} {r.irf:+.2f} pp at {int(r.h)} m' for _, r in pk.iterrows())
nz = sum(1 for _, r in pk.iterrows() if r.lo * r.hi > 0)
footer(fig, 'Peak CPI responses: ' + txt + f'. {"None" if nz == 0 else nz} of the 4 bands exclude zero, so the VAR confirms that no single shock has a clearly measurable effect.', 'VAR on monthly data 2001–2026 (statsmodels). VECM not used: the transformed series are stationary (ADF), so there is no level relation to model. Association, not causation.')
save(fig, G + 'U05_var_impulse_responses')
# U06 rolling coefficients
R = U['ROLL']; fig = plt.figure(figsize=(W, H)); header(fig, 'Rolling 10-year windows: do the effects stay the same over time?', f'Joint-model β at 12 months in 120-month windows, 95% CI  |  break tests: 2014 p {U["BRK"].p.iloc[0]:.3f}, 2020 p {U["BRK"].p.iloc[1]:.3f}')
gs = fig.add_gridspec(1, 4, left=0.06, right=0.98, top=0.8, bottom=0.27, wspace=0.3)
for i, c in enumerate(['brent_yoy', 'usdinr_yoy', 'repo_d12', 'fed_d12']):
    ax = fig.add_subplot(gs[0, i]); g = R[R.factor == c]; tt = ts(pd.PeriodIndex(g.end))
    ax.fill_between(tt, g.lo, g.hi, color=BLUE, alpha=.15, lw=0); ax.plot(tt, g.beta, color=BLUE, lw=1.6); ax.axhline(0, color='#555', lw=.8); ax.set_title(F[c], loc='left', fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.set_xlabel('Window end')
footer(fig, f'Coefficients move a lot between windows and the joint break tests reject stability in 2014 (p {U["BRK"].p.iloc[0]:.3f}) and 2020 (p {U["BRK"].p.iloc[1]:.3f}). One fixed set of numbers for 2001–2026 is therefore a summary, not a law.', SRC)
save(fig, G + 'U06_rolling_coefficients')
# U07 quarterly model
QT = U['QT'].copy(); QN = {'cad_pct_gdp': 'Current account balance (% GDP)', 'credit_yoy': 'Bank credit (% y/y)', 'brent_yoy': 'Brent (% y/y)', 'usdinr_yoy': 'USD/INR (% y/y)', 'repo': 'RBI repo (level, %)'}
fig = plt.figure(figsize=(W, H)); header(fig, 'Quarterly unified model: current account and bank credit added', f'CPI change over the next 4 quarters on all factors together, HAC SE  |  {QT["sample"].iloc[0]}, n = {QT["n"].iloc[0]}, R² = {QT["r2"].iloc[0]:.2f}')
ax = fig.add_axes([0.28, 0.27, 0.45, 0.53]); QT = QT.sort_values('std_beta')
for i, (_, r) in enumerate(QT.iterrows()):
    c = GREEN if r.p < 0.05 else GRAY; sc = r.std_beta / r.beta if r.beta else 0
    ax.plot([r.lo * sc, r.hi * sc], [i, i], color=c, lw=2.2, alpha=.55); ax.plot(r.std_beta, i, 'o', color=c, ms=9)
    ax.text(1.04, i, f'β {r.beta:+.3f} (CI {r.lo:+.3f} to {r.hi:+.3f}), p {r.p:.3f}', transform=mt.blended_transform_factory(ax.transAxes, ax.transData), fontsize=9.5, va='center')
ax.set_yticks(range(len(QT))); ax.set_yticklabels([QN[f] for f in QT.factor]); ax.axvline(0, color='#555', lw=.8); ax.set_xlabel('Standardized β (4 quarters ahead)')
footer(fig, 'In quarterly data a smaller current-account deficit (higher balance) and slower bank credit go with lower CPI a year later (both p < 0.05); 24 years of quarters (n = 96) keep the bands wide.',
       'FRED INDB6BLTT02STSAQ (OECD), CRDQINBPABIS (BIS), Brent, EXINUS; RBI repo; CPI quarterly average. Association, not causation.')
save(fig, G + 'U07_quarterly_model')
# Excel + zips
with pd.ExcelWriter(O + 'unified_model.xlsx') as xw:
    pd.DataFrame({'Item': ['Model', 'Sample', 'Grades', 'Per-unit idea', 'Not in the model'], 'Note': [
        'Joint local projection of CPI(t+h) − CPI(t−1) on 7 monthly factors + 2 CPI lags, HAC SE, h = 3/6/12/24',
        f'{U["sample"][0]} to {U["sample"][1]} (n = {U["sample"][2]} at h = 12)',
        'Reliable: ≥2 horizons significant after BH with expected sign; Weak: one, or only before BH; Unsupported: none, or wrong sign',
        'One-SD effect = β × SD of the factor: puts every factor in pp of CPI per typical move; Shapley share splits the added R²',
        'Domestic food (part of CPI), FPI equity (2019+ only), M3 (to 2018), monsoon (annual), FPI debt / fuel taxes / import prices (Not Available)']}).to_excel(xw, sheet_name='README', index=False)
    SC.to_excel(xw, sheet_name='Factor_scorecard', index=False); LP.to_excel(xw, sheet_name='Joint_LP_by_horizon', index=False); U['VIF'].to_excel(xw, sheet_name='VIF', index=False)
    U['SHP'].to_excel(xw, sheet_name='Shapley_R2', index=False); U['SH'].to_excel(xw, sheet_name='Ridge_Lasso', index=False); pd.DataFrame([U['OSUM']]).to_excel(xw, sheet_name='OOS_summary', index=False)
    U['OOS'].astype({'origin': str, 'target': str}).to_excel(xw, sheet_name='OOS_forecasts', index=False); U['BRK'].to_excel(xw, sheet_name='Break_tests', index=False)
    U['IRF'].to_excel(xw, sheet_name='VAR_IRF', index=False); U['QT'].to_excel(xw, sheet_name='Quarterly_model', index=False)
    U['CON'].reset_index().astype({'index': str}).rename(columns={'index': 'month'}).to_excel(xw, sheet_name='Unified_index', index=False)
print('done')
