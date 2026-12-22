"""Household, rupee-reserve and fuel arithmetic used on the deck (no estimation; inputs are stated with their sources).
Writes outputs/policy/stats/household_impact.csv and outputs/policy/stats/rbi_groups.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
import pandas as pd
import src_new
m = pd.read_pickle(WORKDIR + 'monthly.pkl')
PK = pd.read_csv(OUTDIR + 'policy/stats/policy_packages.csv')
LV = pd.read_csv(OUTDIR + 'policy/stats/policy_levers.csv').set_index('lever')
ADV = 'Adverse: food +5 pp all year, oil +10%, rupee 2% weaker'
cpi = lambda pkg: PK[(PK.package.str.startswith(pkg)) & (PK.context == ADV)].cpi.iloc[0]
adverse, p2, rate_only = cpi('Do nothing more'), cpi('Package 2'), cpi('Rate-only')
# Inputs (stated): household monthly spending, HCES 2023-24 (MoSPI), household of average size
URBAN, RURAL, URBAN_FOOD, RURAL_FOOD = 27984.0, 16488.0, 11108.0, 7756.0
excise_2022 = LV.loc['Fuel excise cut, 2022 size (Govt)', 'cpi']          # -0.1911 pp for ₹8 petrol / ₹6 diesel
per_litre_30k = 30000 / 14300                                              # ₹14,300 cr revenue per ₹1 a litre (2022 cut arithmetic)
half_excise = excise_2022 / 2
cap_pkg = p2 - half_excise + excise_2022 * per_litre_30k / 7              # swap the half 2022 cut for the ₹30,000 cr cap (avg of ₹8 and ₹6 = ₹7)
fuel_held = p2 - half_excise                                                # no fuel cut now, money kept for a crude spike
def emi(p, r, n=240): i = r / 1200; return p * i * (1 + i) ** n / ((1 + i) ** n - 1)
RES, IMP = 702.04, m.loc['2025-09':'2026-08', 'imports_bn'].mean()        # RBI weekly reserves incl. gold, 11 Dec 2026; FRED goods imports
H = {'urban_month': URBAN, 'rural_month': RURAL, 'urban_food': URBAN_FOOD, 'rural_food': RURAL_FOOD,
     'adverse_extra_urban': URBAN * (adverse - 5.3) / 100, 'adverse_extra_rural': RURAL * (adverse - 5.3) / 100,
     'p2_saves_urban': URBAN * (adverse - p2) / 100, 'p2_saves_rural': RURAL * (adverse - p2) / 100,
     'rateonly_saves_urban': URBAN * (adverse - rate_only) / 100, 'rateonly_saves_rural': RURAL * (adverse - rate_only) / 100,
     'food5_urban': URBAN_FOOD * 0.05, 'food5_rural': RURAL_FOOD * 0.05,
     'emi_10L_85': emi(1e6, 8.5), 'emi_10L_875': emi(1e6, 8.75), 'emi_up_25bp': emi(1e6, 8.75) - emi(1e6, 8.5),
     'cap_pkg_cpi': cap_pkg, 'cap_saves_urban': URBAN * (adverse - cap_pkg) / 100, 'cap_saves_rural': RURAL * (adverse - cap_pkg) / 100,
     'fuel_30k_cut_per_litre': per_litre_30k, 'fuel_30k_cut_per10l': per_litre_30k * 10,
     'fuel_held_cpi': fuel_held, 'fuel_held_saves_pp': adverse - fuel_held, 'fuel_held_saves_urban': URBAN * (adverse - fuel_held) / 100,
     'fuel_held_saves_rural': RURAL * (adverse - fuel_held) / 100,
     'reserves_incl_gold_bn_11dec2026': RES, 'avg_goods_imports_bn_sep25_aug26': IMP, 'import_cover_months': RES / IMP,
     'headroom_over_9m_bn': RES - 9 * IMP, 'headroom_over_9_5m_bn': RES - 9.5 * IMP}
pd.Series(H, name='value').to_csv(OUTDIR + 'policy/stats/household_impact.csv')
# Reserve stress from FRED reserves excluding gold (valuation changes included)
r = m.reserves_usd_mn.dropna() / 1000; f12, f3 = (r - r.shift(12)).min(), (r - r.shift(3)).min()
k = sorted(src_new.NGDP); ngdp_lakh_cr = sum(src_new.NGDP[x] for x in k[-4:]) / 1e6   # million INR -> lakh crore
G = [('reserve_headroom_over_9m_bn', round(RES - 9 * IMP, 2), 'own: reserves - 9 x average monthly imports'),
     ('worst_12m_fall_bn', round(-f12, 1), 'FRED reserves excl. gold, includes valuation'),
     ('months_to_floor_at_2022_pace', round((RES - 9 * IMP) / (-f12 / 12), 1), 'own arithmetic'),
     ('worst_3m_fall_bn', round(-f3, 1), 'FRED reserves excl. gold, includes valuation'),
     ('months_to_floor_at_late2024_pace', round((RES - 9 * IMP) / (-f3 / 3), 1), 'own arithmetic'),
     ('fuel_30k_pct_gdp', round(30000 / (ngdp_lakh_cr * 1e5) * 100, 4), f'₹30,000 cr / nominal GDP ₹{ngdp_lakh_cr:.1f} lakh cr (last 4 quarters)'),
     ('food_measures_pct_gdp', round(LV.loc[[i for i in LV.index if i.lower().startswith('food')][0], 'fiscal'], 3), 'policy_levers.csv (food measures, fiscal cost)'),
     ('rate_gap_pp_low', 1.75, 'repo 6.00 (4 Dec 2026) - Fed upper 4.25 (9 Dec 2026)'), ('rate_gap_pp_high', 2.0, 'repo 6.00 - Fed lower 4.00'),
     ('credit_growth_per_25bp_pp', round(LV.loc['Repo +25 bps (RBI)', 'credit'], 3), 'own quarterly LP, 12 m (policy_levers.csv)'),
     ('emi_per_10L_per_25bp_rs', round(H['emi_up_25bp'], 1), 'household_impact.csv'),
     ('eblr_share_floating_loans_pct_jun2026', 68.2, 'RBI press release 30 Sep 2026'), ('mclr_share_floating_loans_pct_jun2026', 29.6, 'RBI press release 30 Sep 2026'),
     ('sbi_eblr_new_pct', 8.65, 'Free Press Journal 15 Dec 2026 (from 8.15)'), ('sbi_rllr_new_pct', 8.25, 'Free Press Journal 15 Dec 2026 (from 7.75)'),
     ('gsec10_22dec2026_pct', 7.26, 'Trading Economics 22 Dec 2026'), ('fy27_fiscal_deficit_target_pct', 4.3, 'PIB 1 Feb 2026'),
     ('japan_bsa_bn', 75, 'RBI press release 2 Mar 2026 (effective 28 Feb 2026)')]
pd.DataFrame(G, columns=['item', 'value', 'source']).to_csv(OUTDIR + 'policy/stats/rbi_groups.csv', index=False)
print(pd.Series(H).round(3).to_string())
