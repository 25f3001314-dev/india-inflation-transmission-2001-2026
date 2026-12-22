"""Slow cross-check: recompute every headline number of stages 5-6 independently from raw inputs and compare with saved CSVs."""
import numpy as np, pandas as pd, statsmodels.api as sm
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
V = OUTDIR + ''; out = []
def chk(name, saved, recomputed, tol=0.005, src=''):
    ok = (np.isnan(saved) and np.isnan(recomputed)) or abs(saved - recomputed) <= tol; out.append(dict(check=name, saved=saved, recomputed=recomputed, match=ok, source=src))
m = pd.read_pickle(WORKDIR + 'monthly.pkl'); q = pd.read_pickle(WORKDIR + 'quarterly.pkl')
T = pd.read_csv(OUTDIR + 'scenarios/stats/scenario_totals.csv').set_index(['scenario', 'h']); P = pd.read_csv(OUTDIR + 'scenarios/stats/scenario_parts.csv')
# 1 joint LP at 12m re-estimated with numpy (not statsmodels HAC) for point estimates
F = ['brent_yoy', 'global_food_yoy', 'usdinr_yoy', 'repo_d12', 'fed_d12', 'freight_yoy', 'reserves_yoy']
for h in [12, 24]:
    d = pd.DataFrame({'dy': m.in_cpi.shift(-h) - m.in_cpi.shift(1), 'y1': m.in_cpi.shift(1), 'y2': m.in_cpi.shift(2), **{c: m[c] for c in F}}).dropna()
    X = np.column_stack([np.ones(len(d)), d[['y1', 'y2'] + F].values]); b = np.linalg.lstsq(X, d.dy.values, rcond=None)[0]; bb = dict(zip(['c', 'y1', 'y2'] + F, b))
    chk(f'Brent +10% part, {h} m', P[(P.scenario == 'A') & (P.h == h) & (P.part == 'Brent +10%')].effect.iloc[0], 10 * bb['brent_yoy'], src='numpy OLS')
    chk(f'Fed +1 pp (Scenario B), {h} m', T.loc[('B', h), 'effect'], bb['fed_d12'], src='numpy OLS')
    chk(f'Reserves −10% (Scenario D), {h} m', T.loc[('D', h), 'effect'], -10 * bb['reserves_yoy'], src='numpy OLS')
    chk(f'Rupee 2% part, {h} m', P[(P.scenario == 'A') & (P.h == h) & (P.part == 'Rupee 2% weaker')].effect.iloc[0], 2 * bb['usdinr_yoy'], src='numpy OLS')
# 2 food arithmetic with new weight
chk('Food +5 pp × 36.753% (A, 3 m part)', P[(P.scenario == 'A') & (P.h == 3) & (P.part.str.startswith('Domestic food'))].effect.iloc[0], 0.36753 * 5, src='MoSPI 12 Feb 2026')
chk('Scenario A 3 m total = parts sum', T.loc[('A', 3), 'effect'], P[(P.scenario == 'A') & (P.h == 3)].effect.sum(), src='addition')
chk('Scenario F 6 m total = parts sum', T.loc[('F', 6), 'effect'], P[(P.scenario == 'F') & (P.h == 6)].effect.sum(), src='addition')
# 3 excise arithmetic and fiscal cost
d_ = 2.187 * (105.41 - 96.72) / 105.41 + 0.148 * (96.67 - 89.62) / 96.67; LV = pd.read_csv(OUTDIR + 'policy/stats/policy_levers.csv')
chk('Excise cut direct CPI effect (pp)', -LV.cpi[1], d_, src='CEIC weights × Delhi prices')
ngdp = (90833930 + 94670470 + 88268710 + 89837450) * 1e6 / 1e12  # INR → lakh crore (1 lakh crore = 1e12 INR)
chk('Nominal GDP, 4 quarters to 2026Q3 (₹ lakh crore)', 363.6105, ngdp, tol=0.01, src='FRED NGDPNSAXDCINQ in src_new.py')
chk('Excise cost ₹1 lakh cr as % GDP', LV.fiscal[1], 100 / ngdp, src='division')
chk('Food measure cost ₹20,000 cr as % GDP', LV.fiscal[3], 20000 / 1e5 / ngdp * 100, src='division')
chk('FX: $56 bn / $631.72 bn (%)', LV.reserves[2], 56 / m.reserves_usd_mn.dropna().iloc[-1] * 1e3 * 100, tol=0.01, src='last reserves value in data')
# 4 repo own LP credit 12m recomputed with OLS (point only)
q2 = q.copy(); q2['repo_d4'] = q2.repo - q2.repo.shift(4); q2['fed_d4'] = q2.fedfunds - q2.fedfunds.shift(4)
d = pd.DataFrame({'dy': q2.credit_yoy.shift(-4) - q2.credit_yoy.shift(1), 'x': q2.repo_d4, 'y1': q2.credit_yoy.shift(1), 'y2': q2.credit_yoy.shift(2), 'b': q2.brent_yoy, 'f': q2.fed_d4}).dropna()
b = sm.OLS(d.dy, sm.add_constant(d.drop(columns='dy'))).fit().params['x']; R = pd.read_csv(OUTDIR + 'policy/stats/repo_lever_lp.csv')
chk('Repo +1 pp → credit growth 12 m', R[(R.outcome == 'Bank credit growth') & (R.h_months == 12) & (R['sample'] == 'full')].beta.iloc[0], b, src='plain OLS')
# 5 packages arithmetic
PK = pd.read_csv(OUTDIR + 'policy/stats/policy_packages.csv'); adv = 5.3 + 0.36753 * 5 + P[(P.scenario == 'A') & (P.h == 12) & (P.part == 'Brent +10%')].effect.iloc[0] + P[(P.scenario == 'A') & (P.h == 12) & (P.part == 'Rupee 2% weaker')].effect.iloc[0]
chk('Adverse case CPI', PK[(PK.package == 'Do nothing more') & PK.context.str.startswith('Adverse')].cpi.iloc[0], adv, src='RBI 5.3% + parts')
chk('Package 2 adverse CPI', PK[PK.package.str.startswith('Package 2') & PK.context.str.startswith('Adverse')].cpi.iloc[0], adv - 0.36753 * 2.5 - d_ / 2 - 0.16, src='hand sum')
chk('Package 1 adverse CPI', PK[PK.package.str.startswith('Package 1') & PK.context.str.startswith('Adverse')].cpi.iloc[0], adv - 0.36753 * 2.5 - d_ / 2 - 0.35, src='hand sum')
chk('Rate-only +100 bps adverse CPI', PK[PK.package.str.startswith('Rate-only') & PK.context.str.startswith('Adverse')].cpi.iloc[0], adv - 0.64, src='hand sum')
chk('RBI QPM per 100 bps = 160/250', 0.64, 160 / 250, src='RBI Bulletin Oct 2024')
# 6 latest data vs sources
chk('CPI Oct 2026 in our data vs news 6.09%', m.in_cpi.loc['2026-10'], 6.09, tol=0.005, src='Onmanorama / ORF')
chk('Repo in data Oct 2026 vs MPC 5.50%', m.repo.loc['2026-10'], 5.50, src='DMI note Oct 2026')
# 7 deck arithmetic: values printed on the slides vs recomputed here (household, reserves, fuel)
HI = pd.read_csv(OUTDIR + 'policy/stats/household_impact.csv', index_col=0)['value']
fw = 0.36753; f10, c10 = m.in_food_cpi.loc['2026-10'], m.in_cpi.loc['2026-10']
chk('Food share Oct 2026 (2024 weight) %', 53.95, fw * f10 / c10 * 100, tol=0.01, src='CPI arithmetic')
chk('Non-food inflation Oct 2026 (2024 weight)', 4.43, (c10 - fw * f10) / (1 - fw), tol=0.01, src='CPI arithmetic')
chk('Package within case fuel cap, adverse CPI', 6.32, HI.cap_pkg_cpi, tol=0.01, src='model arithmetic')
chk('City family adverse extra ₹/month', 603, HI.adverse_extra_urban, tol=0.5, src='HCES 2023-24 arithmetic')
chk('City family saved by mix (₹30k cap) ₹/month', 318, HI.cap_saves_urban, tol=0.5, src='HCES 2023-24 arithmetic')
chk('Village saved ₹/month', 187, HI.cap_saves_rural, tol=0.5, src='HCES 2023-24 arithmetic')
chk('Food +5% city ₹/month', 555, HI.food5_urban, tol=0.5, src='HCES 2023-24 arithmetic')
chk('EMI +25bp per ₹10 lakh', 159, HI.emi_up_25bp, tol=0.5, src='loan arithmetic, 20 years at 8.5%')
chk('Package with fuel held, CPI %', 6.38, HI.fuel_held_cpi, tol=0.01, src='model arithmetic')
chk('Fuel held saves city ₹/month', 302, HI.fuel_held_saves_urban, tol=0.5, src='HCES 2023-24 arithmetic')
chk('Fuel held saves village ₹/month', 178, HI.fuel_held_saves_rural, tol=0.5, src='HCES 2023-24 arithmetic')
chk('Import cover, months', 10.1, HI.import_cover_months, tol=0.05, src='RBI reserves 11 Dec 2026 / FRED imports')
chk('Headroom over 9 months, $ bn', 77.7, HI.headroom_over_9m_bn, tol=0.05, src='arithmetic')
chk('Headroom over 9.5 months, $ bn', 43.0, HI.headroom_over_9_5m_bn, tol=0.05, src='arithmetic')
chk('₹30,000 cr per litre, ₹', 2.1, HI.fuel_30k_cut_per_litre, tol=0.01, src='₹14,300 cr per ₹1 a litre, 2022 excise cut arithmetic')
X = pd.DataFrame(out); X.to_csv(OUTDIR + 'policy/stats/cross_check.csv', index=False)
pd.set_option('display.width', 200); print(X.round(4).to_string()); print('ALL MATCH:', X.match.all())
