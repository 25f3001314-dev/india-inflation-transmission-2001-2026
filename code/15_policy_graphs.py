import os, sys, zipfile, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
O = OUTDIR + 'policy/'; G = O + 'graphs/'
C = pd.read_csv(O + 'stats/policy_combinations.csv'); PK = pd.read_csv(O + 'stats/policy_packages.csv'); REPO = pd.read_csv(O + 'stats/repo_lever_lp.csv')
J = pd.read_csv(OUTDIR + 'scenarios/stats/scenario_parts.csv')
def jp(part, h=12): r = J[(J.part == part) & (J.h == h)].iloc[0]; return r.effect, r.lo, r.hi
def rp(o): r = REPO[(REPO.outcome == o) & (REPO.h_months == 12) & (REPO['sample'] == 'full')].iloc[0]; return r.beta, r.lo, r.hi
ob = jp('Brent +10%'); orr = jp('Rupee 2% weaker'); orr = tuple(x * 2.5 for x in orr); of = jp('Fed +1 pp'); rc = rp('CPI inflation'); rg = rp('Real GDP growth')
ROWS = [  # label, ours (e, lo, hi), [(source label, value)]
    ('Oil +10% → CPI', ob, [('RBI Bulletin Jul 2025 (same month)', 0.20), ('RBI MPR Oct 2025 (full pass-through)', 0.30)]),
    ('Rupee 5% weaker → CPI', orr, [('RBI MPR Oct 2025', 0.35), ('Patra et al. 2018 (15 bps per 1%)', 0.75)]),
    ('Repo +1 pp → CPI', rc, [('RBI QPM, Patra et al. 2024 (scaled, ~2 yrs)', -0.64)]),
    ('Repo +1 pp → GDP growth', rg, [('RBI QPM, Patra et al. 2024 (scaled)', -0.64)]),
    ('Fed +1 pp → CPI', of, []),
    ('Excise cut 2022 size → CPI', (-0.191, np.nan, np.nan), [('India Ratings: direct', -0.225), ('India Ratings: with indirect', -0.40)])]
fig = plt.figure(figsize=(W, 7.5)); header(fig, 'Our estimates next to RBI and other published estimates', '12-month effect in percentage points. Navy dot = this study (line = 95% CI); grey marks = published estimates')
ax = fig.add_axes([0.25, 0.24, 0.5, 0.58]); MK = ['D', 's', '^']
for i, (lab, e, src) in enumerate(ROWS):
    y = len(ROWS) - 1 - i; ax.plot(e[0], y, 'o', color=NAVY, ms=8, zorder=3)
    if not np.isnan(e[1]): ax.hlines(y, e[1], e[2], color=NAVY, lw=2)
    for j, (sl, v) in enumerate(src): ax.plot(v, y + 0.18 * (j + 1), MK[j], color='#8a8a8a', ms=7)
    txt = '; '.join(f'{sl}: {v:+.2f}' for sl, v in src) if src else 'RBI WP (Pratap & Sonna 2023): after 2008 a Fed rise lowers India output and inflation; no size given'
    import textwrap; fig.text(0.765, 0.24 + 0.58 * (y + 0.5) / len(ROWS), textwrap.fill(txt, 52), fontsize=8.6, color='#444', va='center')
    note = ' (arithmetic)' if np.isnan(e[1]) else f'  {e[0]:+.2f} ({e[1]:+.2f} to {e[2]:+.2f})'
    fig.text(0.245, 0.24 + 0.58 * (y + 0.5) / len(ROWS), lab + '\n' + note.strip(), fontsize=9.5, ha='right', va='center')
ax.axvline(0, color='#555', lw=.8); ax.set_yticks([]); ax.set_ylim(-0.5, len(ROWS) - 0.2); ax.set_xlabel('pp'); ax.tick_params(labelsize=9)
footer(fig, 'Oil and rupee: our estimates sit close to RBI numbers. Repo: our data cannot separate the rate effect (RBI raises rates when inflation is high), so the RBI model value is used in the policy choice.',
       'Sources: RBI Bulletin Jul 2025 (Kundu, Tewari, Bhattacharyya, via Business Today); RBI MPR Oct 2025 (Balance of Risks); Patra, Khundrakpam, John, RBI WP 02/2018; Patra, Bhattacharyya, John, Kumar, RBI Bulletin 21 Oct 2024; Pratap & Sonna, RBI Bulletin Feb 2023; India Ratings via Business Standard 23 May 2022.')
save(fig, G + 'O01_estimates_vs_economists')
# Pareto chart, adverse context, repo scale 1
A = C[(C.context.str.startswith('Adverse')) & (C.repo_effect_scale == 1.0)]
fig = plt.figure(figsize=(W, 7.5)); header(fig, 'Policy choices in the adverse case: inflation against growth', '60 combinations of repo, excise cut, FX smoothing and food measures. Lower-left is better. Colour = fiscal cost (% of GDP)')
ax = fig.add_axes([0.07, 0.24, 0.6, 0.58]); sc = ax.scatter(A.gdp_loss, A.cpi, c=A.fiscal_pct_gdp, cmap='Greys', vmin=-0.05, vmax=0.35, s=np.where(A.reserves_used_pct > 0, 70, 35), edgecolor='#333', lw=.5)
pf = A[A.pareto].sort_values('gdp_loss'); ax.axvline(0.25, color=ORANGE, ls='--', lw=1); ax.text(0.26, A.cpi.max(), 'growth-loss limit 0.25 pp', color=ORANGE, fontsize=9, va='top')
ax.axhline(4, color=GREEN, ls=':', lw=1); ax.text(A.gdp_loss.max(), 4.05, 'CPI target 4%', color=GREEN, fontsize=9, ha='right')
for nm, mk in [('Do nothing more', 'X'), ('Rate-only: repo +100 bps', 'P'), ('Package 1 (constraint optimum): food + half excise cut + FX smoothing', '*'), ('Package 2 (no reserves used): food + half excise cut + repo +25 bps', 'o')]:
    r = PK[(PK.package == nm) & PK.context.str.startswith('Adverse')].iloc[0]; ax.scatter(r.gdp_loss, r.cpi, marker=mk, s=220, color=BLUE if mk != 'P' else RED, zorder=4, edgecolor='white')
    ax.annotate(nm.split(':')[0] if '(' in nm else nm, (r.gdp_loss, r.cpi), xytext=(8, 6), textcoords='offset points', fontsize=9.5)
ax.set_xlabel('GDP growth loss (pp)'); ax.set_ylabel('CPI inflation after ~12 months (%)'); cax = fig.add_axes([0.705, 0.30, 0.01, 0.46]); cb = fig.colorbar(sc, cax=cax); cb.set_label('fiscal cost, % of GDP', fontsize=9); cb.ax.tick_params(labelsize=8)
fig.text(0.79, 0.78, 'Packages (adverse case)', fontsize=11, weight='bold')
for i, (_, r) in enumerate(PK[PK.context.str.startswith('Adverse')].iterrows()):
    fig.text(0.79, 0.72 - i * 0.11, f"{r.package.split(':')[0]}\nCPI {r.cpi:.2f}%  |  GDP −{r.gdp_loss:.2f} pp\nfiscal {r.fiscal_pct_gdp:.2f}% GDP  |  reserves {r.reserves_used_pct:.1f}%", fontsize=9, va='top')
footer(fig, 'A repo-only answer buys 0.64 pp lower CPI for 0.64 pp lower growth. Food measures plus a smaller excise cut lower CPI more at a small growth cost, if the food measures work as assumed.',
       'Adverse case = RBI Dec-2026 projection for Q2 FY28 (5.3%) + food +5 pp all year (36.75% weight) + oil +10% and rupee 2% (own joint LP). Lever effects: see policy_levers.csv. Effects added linearly (assumption). Large dots use reserves.')
save(fig, G + 'O02_policy_tradeoff_pareto')
# Package waterfall
fig = plt.figure(figsize=(W, 7.5)); header(fig, 'How Package 2 brings CPI down in the adverse case', 'Step-by-step change in CPI inflation after ~12 months (pp); no reserves used')
ax = fig.add_axes([0.07, 0.24, 0.86, 0.58]); start = 5.3 + 0.36753 * 5 + jp('Brent +10%')[0] + jp('Rupee 2% weaker')[0]
steps = [('RBI projection\nQ2 FY28', 5.3, 'abs'), ('Food +5 pp\n(arithmetic)', 0.36753 * 5, 'd'), ('Oil +10%\n(Weak)', jp('Brent +10%')[0], 'd'), ('Rupee 2%\n(Unsupported)', jp('Rupee 2% weaker')[0], 'd'),
         ('Adverse\ncase', start, 'abs'), ('Food measures\n(assumed: halve)', -0.36753 * 2.5, 'd'), ('Half excise cut\n(arithmetic)', -0.191 / 2, 'd'), ('Repo +25 bps\n(RBI model)', -0.16, 'd')]
lvl = 0; xs = []
for i, (lab, v, k) in enumerate(steps):
    if k == 'abs': ax.bar(i, v, color=NAVY, width=.6); lvl = v; ax.text(i, v + .08, f'{v:.2f}%', ha='center', fontsize=10)
    else: ax.bar(i, v, bottom=lvl, color=RED if v > 0 else GREEN, width=.6); ax.text(i, max(lvl, lvl + v) + .08, f'{v:+.2f}', ha='center', fontsize=10); lvl += v
    xs.append(lab)
end = lvl; ax.bar(len(steps), end, color=BLUE, width=.6); ax.text(len(steps), end + .08, f'{end:.2f}%', ha='center', fontsize=10, weight='bold'); xs.append('With\nPackage 2')
ax.axhline(4, color=GREEN, ls=':', lw=1); ax.axhline(6, color=ORANGE, ls=':', lw=1); ax.text(len(steps) + .5, 4.08, '4% target', fontsize=9, va='bottom', ha='center', color=GREEN); ax.text(len(steps) + .5, 6.08, '6% upper band', fontsize=9, va='bottom', ha='center', color=ORANGE)
ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, fontsize=9.5); ax.set_ylim(0, 8.3); ax.set_ylabel('%'); ax.set_xlim(-.6, len(xs) + .4)
footer(fig, f'Even with the package, CPI stays near {end:.1f}% in the adverse case, above the 6% band edge: a full food shock cannot be undone in one year without a large growth cost.',
       'Sources: RBI MPC 4 Dec 2026 (via Business Standard); MoSPI CPI-2024 weights; own joint model; RBI QPM via RBI Bulletin Oct 2024; CEIC/MoSPI fuel weights and Delhi pump prices 22 May 2022. Food measure effect is an assumption.')
save(fig, G + 'O03_package2_waterfall')
print('ok', round(end, 3))
