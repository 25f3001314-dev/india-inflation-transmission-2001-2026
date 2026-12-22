"""Stage 6: multi-objective policy choice. No new estimation beyond 13_repo_lever.py; every lever number has a source column.
Horizon: about 12 months. Effects are added linearly (assumption). Literature numbers are point values without CI unless the source gives one."""
import itertools, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
O = OUTDIR + 'policy/'
REPO = pd.read_csv(O + 'stats/repo_lever_lp.csv')
def own(outcome, h=12, sample='full'):
    r = REPO[(REPO.outcome == outcome) & (REPO.h_months == h) & (REPO['sample'] == sample)].iloc[0]; return r.beta, r.lo, r.hi
NGDP_LCR = (90833930 + 94670470 + 88268710 + 89837450) / 1e6  # ₹ lakh crore, sum of 4 quarters 2025Q4..2026Q3 (IMF/FRED NGDPNSAXDCINQ, million INR)
RES_BN = 631.72  # forex reserves, US$ bn, Sep 2026 (series in monthly.pkl)
cpi_ip, cpi_lo, cpi_hi = own('CPI inflation'); cr_b, cr_lo, cr_hi = own('Bank credit growth'); ip_b, ip_lo, ip_hi = own('Industrial production growth'); gdp_b, gdp_lo, gdp_hi = own('Real GDP growth')
L = []
def add(**k): L.append(k)
# 1) Repo, per +25 bps
add(lever='Repo +25 bps (RBI)', unit='per 25 bps', cpi=-0.64 / 4, cpi_src='RBI QPM: 250 bps → −160 bps headline inflation by Q2 FY25 (Patra et al., RBI Bulletin Oct 2024), scaled linearly; effect builds over ~2 years',
    cpi_own=f'own LP 12 m: {cpi_ip/4:+.3f} per 25 bps (CI {cpi_lo/4:+.3f} to {cpi_hi/4:+.3f}), not identified (reverse causality)',
    gdp=-0.64 / 4, gdp_src='same RBI QPM: aggregate demand −160 bps for 250 bps, scaled', gdp_own=f'own LP 12 m: GDP {gdp_b/4:+.3f} (CI incl. 0); IP {ip_b/4:+.3f} ({ip_lo/4:+.3f} to {ip_hi/4:+.3f})',
    credit=cr_b / 4, credit_src=f'own quarterly LP 12 m (2001-2026): {cr_b/4:+.3f} pp per 25 bps (CI {cr_lo/4:+.3f} to {cr_hi/4:+.3f})',
    fiscal=np.nan, fiscal_src='Not Available (interest cost on government debt not estimated)', reserves=0.0, reserves_src='no direct use')
# 2) Excise cut: 2022-size = ₹8/l petrol, ₹6/l diesel
p_cut, d_cut = (105.41 - 96.72) / 105.41, (96.67 - 89.62) / 96.67
direct = 2.187 * p_cut + 0.148 * d_cut
add(lever='Fuel excise cut, 2022 size (Govt)', unit='₹8/l petrol, ₹6/l diesel', cpi=-direct,
    cpi_src=f'arithmetic: CPI-2012 weights petrol 2.187%, diesel 0.148% (CEIC/MoSPI) × Delhi price fall {p_cut*100:.1f}% / {d_cut*100:.1f}% (Business Today 22 May 2022) = {direct:.3f} pp; India Ratings: 20-25 bps direct, ~40 bps with indirect (Business Standard 23 May 2022). Only if retail prices actually fall (in 2026 OMCs absorbed part of the cut)',
    cpi_own='Not Available (no retail fuel price series; 2024-base fuel weights not found)', gdp=np.nan, gdp_src='Not Available', gdp_own='',
    credit=0.0, credit_src='no direct link', fiscal=100000 / 1e5 / NGDP_LCR * 100,
    fiscal_src=f'₹1 lakh crore a year (FM, May 2022, via Scroll/Business Standard) / nominal GDP ₹{NGDP_LCR:.1f} lakh crore (4 quarters to 2026Q3). ICRA (Nov 2026): ₹15,000-16,000 crore a year per ₹1/l',
    reserves=0.0, reserves_src='no direct use')
# 3) FX intervention that stops a 5% extra depreciation
add(lever='FX intervention: stop 5% extra rupee fall (RBI)', unit='5% less depreciation', cpi=-0.35, cpi_src='RBI MPR Oct 2025: INR 5% weaker → inflation +35 bps, growth +25 bps',
    cpi_own=f'own joint LP 12 m: rupee 5% → {0.12709378*2.5:+.2f} pp (CI incl. 0); Patra et al. 2018: 15 bps per 1%', gdp=-0.25, gdp_src='RBI MPR Oct 2025 (export channel lost)', gdp_own='',
    credit=0.0, credit_src='no direct link', fiscal=0.0, fiscal_src='none (central bank balance sheet)', reserves=56 / RES_BN * 100,
    reserves_src='episode, not estimated: 2022 drawdown ≈ $56 bn to 29 Jul 2022 (RBI Bulletin Aug 2022 via Business Standard) while the rupee still fell; share of Sep-2026 reserves $631.7 bn')
# 4) Food supply measures (buffer stock sales, stock limits, import duty cuts, price stabilisation fund)
add(lever='Food supply measures (Govt)', unit='halve a 5 pp food shock', cpi=-0.36753 * 2.5, cpi_src='assumption: measures cut food inflation by 2.5 pp; × CPI-2024 food weight 36.75% (MoSPI). No estimate of how much the measures really achieve',
    cpi_own='own data: domestic food is the largest short-run driver (chapter 5)', gdp=np.nan, gdp_src='Not Available (export curbs can lower farm income)', gdp_own='',
    credit=0.0, credit_src='no direct link', fiscal=(5000, 20000), fiscal_src='Price Stabilisation Fund ₹5,000 crore now; ₹10,000-20,000 crore suggested (S Adikesavan, Onmanorama 30 Nov 2026)', reserves=0.0, reserves_src='no direct use')
LV = pd.DataFrame(L)
food_fis = [x / 1e5 / NGDP_LCR * 100 for x in (5000, 20000)]; LV.at[3, 'fiscal'] = food_fis[1]  # use the high end (conservative)
LV.to_csv(O + 'stats/policy_levers.csv', index=False)
# contexts: RBI Dec-2026 projection for Q2 FY28 (5.3%, GDP 7.3%) and an adverse case adding chapter-5 own estimates
BASE = dict(name='RBI baseline', cpi=5.3, gdp=7.3)
ADV = dict(name='Adverse: food +5 pp all year, oil +10%, rupee 2% weaker', cpi=5.3 + 0.36753 * 5 + 0.18944287 + 0.12709378, gdp=7.3)
rows = []
for ctx in (BASE, ADV):
    for r25, ex, fx, fd in itertools.product(range(5), (0, 0.5, 1), (0, 1), (0, 1)):
        for rep_scale in (1.0, 0.5):
            d_cpi = r25 * LV.cpi[0] * rep_scale + ex * LV.cpi[1] + fx * LV.cpi[2] + fd * LV.cpi[3]
            d_gdp = r25 * LV.gdp[0] * rep_scale + fx * LV.gdp[2]
            fis = ex * LV.fiscal[1] + fd * LV.fiscal[3]; res = fx * LV.reserves[2]; cred = r25 * LV.credit[0]
            rows.append(dict(context=ctx['name'], repo_effect_scale=rep_scale, repo_extra_bps=25 * r25, excise_cut=ex, fx_intervention=fx, food_measures=fd,
                             cpi=ctx['cpi'] + d_cpi, gdp=ctx['gdp'] + d_gdp, gdp_loss=-d_gdp, fiscal_pct_gdp=fis, reserves_used_pct=res, credit_change=cred))
C = pd.DataFrame(rows)
def pareto(df):
    v = df[['cpi', 'gdp_loss', 'fiscal_pct_gdp', 'reserves_used_pct']].values; keep = []
    for i in range(len(v)):
        dom = ((v <= v[i]).all(1) & (v < v[i]).any(1)).any(); keep.append(not dom)
    return keep
C['pareto'] = False
for (c, s), g in C.groupby(['context', 'repo_effect_scale']): C.loc[g.index, 'pareto'] = pareto(g)
# constraint rule (user: do not sacrifice GDP/jobs; ICRA: fiscal slippage room ~0.2% of GDP): gdp_loss <= 0.25, fiscal <= 0.3, reserves <= 10
C['feasible'] = (C.gdp_loss <= 0.25 + 1e-9) & (C.fiscal_pct_gdp <= 0.30 + 1e-9) & (C.reserves_used_pct <= 10 + 1e-9)
# loss (judgement): squared CPI gap to the 4% target, squared GDP growth loss (pp), squared fiscal cost (% of GDP), squared reserves used (per 10% of stock)
W = {'balanced': (1, 1, 1, 1), 'inflation first': (2, 1, 1, 1), 'growth first': (1, 2, 1, 1)}
for k, (wp, wy, wf, wr) in W.items():
    C['loss_' + k] = wp * (C.cpi - 4) ** 2 + wy * C.gdp_loss.clip(lower=0) ** 2 + wf * C.fiscal_pct_gdp ** 2 + wr * (C.reserves_used_pct / 10) ** 2
C.to_csv(O + 'stats/policy_combinations.csv', index=False)
best = []
for (c, s), g in C.groupby(['context', 'repo_effect_scale']):
    f = g[g.feasible].sort_values('cpi').iloc[0]; best.append(dict(rule='lowest CPI within limits', **f.to_dict()))
    for k in W: b = g.sort_values('loss_' + k).iloc[0]; best.append(dict(rule='min loss: ' + k, **b.to_dict()))
B = pd.DataFrame(best); B.to_csv(O + 'stats/policy_best.csv', index=False)
pd.set_option('display.width', 250)
print(LV[['lever', 'cpi', 'gdp', 'credit', 'fiscal', 'reserves']].round(3).to_string())
print(B[['context', 'repo_effect_scale', 'rule', 'repo_extra_bps', 'excise_cut', 'fx_intervention', 'food_measures', 'cpi', 'gdp', 'fiscal_pct_gdp', 'reserves_used_pct', 'credit_change']].round(2).to_string())
print('NGDP lakh cr', round(NGDP_LCR, 1), 'excise fiscal %', round(LV.fiscal[1], 3), 'food fiscal %', [round(x, 3) for x in food_fis], 'adv cpi', round(ADV['cpi'], 3), 'direct', round(direct, 3))
# named packages for the report
PK = {'Do nothing more': (0, 0, 0, 0), 'Rate-only: repo +100 bps': (4, 0, 0, 0), 'Package 1 (constraint optimum): food + half excise cut + FX smoothing': (0, 0.5, 1, 1),
      'Package 2 (no reserves used): food + half excise cut + repo +25 bps': (1, 0.5, 0, 1)}
out = []
for nm, (r25, ex, fx, fd) in PK.items():
    for ctx in ('RBI baseline', ADV['name']):
        g = C[(C.context == ctx) & (C.repo_effect_scale == 1.0) & (C.repo_extra_bps == 25 * r25) & (C.excise_cut == ex) & (C.fx_intervention == fx) & (C.food_measures == fd)].iloc[0]
        out.append(dict(package=nm, context=ctx, cpi=g.cpi, gdp=g.gdp, gdp_loss=g.gdp_loss, fiscal_pct_gdp=g.fiscal_pct_gdp, reserves_used_pct=g.reserves_used_pct, credit_change=g.credit_change, feasible=g.feasible, pareto=g.pareto))
PKD = pd.DataFrame(out); PKD.to_csv(O + 'stats/policy_packages.csv', index=False); print(PKD.round(2).to_string())
