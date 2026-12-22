"""Stage 5: scenarios A-F at 3, 6, 12, 24 months with 95% CI.
Joint-model parts: effect = s'β_h, variance = s'Σ_h s (HAC covariance of the stage-3 joint local projection).
Domestic food: CPI-weight arithmetic (36.75%, 2024 base; 45.86% 2012 base as sensitivity), an accounting identity, no CI. FPI equity: stage-1 single-factor LP (2019-2025, max 12 m).
Monsoon: stage-1 annual regression (next-year CPI). Parts from different models are added with independent variances (assumption)."""
import os, sys, numpy as np, pandas as pd, statsmodels.api as sm
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
O = OUTDIR + 'scenarios/'
m = pd.read_pickle(WORKDIR + 'monthly.pkl')
F = ['brent_yoy', 'global_food_yoy', 'usdinr_yoy', 'repo_d12', 'fed_d12', 'freight_yoy', 'reserves_yoy']
GRADE = pd.read_csv(OUTDIR + 'unified/stats/factor_scorecard.csv').set_index('factor').reliability.to_dict()
H = [3, 6, 12, 24]; B = {}; S = {}
for h in H:
    Dh = pd.DataFrame({'dy': m.in_cpi.shift(-h) - m.in_cpi.shift(1), 'y1': m.in_cpi.shift(1), 'y2': m.in_cpi.shift(2)})
    for c in F: Dh[c] = m[c]
    Dh = Dh.dropna(); r = sm.OLS(Dh.dy, sm.add_constant(Dh.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
    B[h] = r.params[F]; S[h] = r.cov_params().loc[F, F]
LP1 = pd.read_csv(OUTDIR + 'stats/lag_profiles.csv'); FPI = LP1[LP1.factor == 'F07_fpi_equity'].set_index('h')
MON = pd.read_csv(OUTDIR + 'stats/monsoon_annual.csv'); mon = MON[(MON.target == 'in_cpi') & (MON.lag_years == 1)].iloc[0]
FOODW = float(os.environ.get('FOODW', 0.36753))  # CPI 2024 base food & beverages weight (MoSPI, 12 Feb 2026); 2012 base = 0.4586
SUF = os.environ.get('SUF', '')
SHOCK = {'brent': ('brent_yoy', 10, 'Brent +10% (y/y growth 10 pp higher)'), 'rupee': ('usdinr_yoy', 2, 'Rupee 2% weaker (USD/INR y/y +2 pp)'), 'fed': ('fed_d12', 1, 'US Fed rate +1 pp'),
         'reserves': ('reserves_yoy', -10, 'Forex reserves 10% lower (y/y −10 pp; 2022 low was −17.6%)')}
def joint_part(keys, h):
    s = pd.Series(0.0, index=F)
    for k in keys: s[SHOCK[k][0]] += SHOCK[k][1]
    return float(s @ B[h]), float(s.values @ S[h].values @ s.values)
def food(h, pp=5, months=12): return (FOODW * pp if h < months else 0.0), 0.0
def fpi(h, amount=-50):  # ₹ '000 crore; −50 = ₹50,000 crore outflow in a month
    if h not in FPI.index: return np.nan, np.nan
    b = FPI.loc[h, 'beta']; se = (FPI.loc[h, 'hi'] - FPI.loc[h, 'lo']) / (2 * 1.96); return amount * b, (amount * se) ** 2
def monsoon(h, pp=-10):  # 90% of LPA = 10 pp below normal; annual model gives next-year CPI only
    if h != 12: return np.nan, np.nan
    se = (mon.ci_hi - mon.ci_lo) / (2 * 1.96); return pp * mon.slope, (pp * se) ** 2
SC = {'A': ('Scenario A: oil +10%, rupee 2% weaker, domestic food +5%', [('joint', ['brent', 'rupee']), ('food', None)]),
      'B': ('Scenario B: US Fed rate +1 pp', [('joint', ['fed'])]),
      'C': ('Scenario C: FPI equity outflow of ₹50,000 crore in a month', [('fpi', None)]),
      'D': ('Scenario D: forex reserves 10% lower', [('joint', ['reserves'])]),
      'E': ('Scenario E: monsoon failure (90% of LPA) + food supply shock (+5 pp)', [('monsoon', None), ('food', None)]),
      'F': ('Scenario F: all adverse shocks together (A + B + C + D + E)', [('joint', ['brent', 'rupee', 'fed', 'reserves']), ('food', None), ('fpi', None), ('monsoon', None)])}
PARTN = {'brent': 'Brent +10%', 'rupee': 'Rupee 2% weaker', 'fed': 'Fed +1 pp', 'reserves': 'Reserves −10%'}
ROWS, PARTS = [], []
for key, (title, parts) in SC.items():
    for h in H:
        tot, var, ok, na = 0.0, 0.0, True, []
        for kind, arg in parts:
            if kind == 'joint':
                e, v = joint_part(arg, h); tot += e; var += v
                for k in arg:
                    e1, v1 = joint_part([k], h); PARTS.append(dict(scenario=key, h=h, part=PARTN[k], effect=e1, lo=e1 - 1.96 * np.sqrt(v1), hi=e1 + 1.96 * np.sqrt(v1), method='joint LP (stage 3)', grade=GRADE[SHOCK[k][0]]))
            else:
                e, v = {'food': food, 'fpi': fpi, 'monsoon': monsoon}[kind](h)
                nm = {'food': 'Domestic food +5 pp (12 m)', 'fpi': 'FPI outflow ₹50,000 cr', 'monsoon': 'Monsoon 90% of LPA'}[kind]
                meth = {'food': f'CPI-weight arithmetic ({FOODW*100:.2f}%)', 'fpi': 'single-factor LP 2019-2025 (stage 1)', 'monsoon': 'annual regression, next-year CPI (stage 1)'}[kind]
                gr = {'food': 'Arithmetic (assumption)', 'fpi': 'Unsupported / Incorrect', 'monsoon': 'Unsupported / Incorrect'}[kind]
                if np.isnan(e): na.append(nm); PARTS.append(dict(scenario=key, h=h, part=nm, effect=np.nan, lo=np.nan, hi=np.nan, method=meth + ': not estimable at this horizon', grade='Not Available')); continue
                tot += e; var += v; PARTS.append(dict(scenario=key, h=h, part=nm, effect=e, lo=e - 1.96 * np.sqrt(v), hi=e + 1.96 * np.sqrt(v), method=meth, grade=gr))
        only_na = len(na) == len(parts)
        ROWS.append(dict(scenario=key, title=title, h=h, effect=np.nan if only_na else tot, lo=np.nan if only_na else tot - 1.96 * np.sqrt(var), hi=np.nan if only_na else tot + 1.96 * np.sqrt(var),
                         missing_parts='; '.join(na)))
R = pd.DataFrame(ROWS); P = pd.DataFrame(PARTS)
R.to_csv(O + f'stats/scenario_totals{SUF}.csv', index=False); P.to_csv(O + f'stats/scenario_parts{SUF}.csv', index=False)
pd.set_option('display.width', 220); print(R[['scenario', 'h', 'effect', 'lo', 'hi', 'missing_parts']].round(3).to_string())
print(P[P.scenario.isin(['A', 'F'])].round(3).to_string())
