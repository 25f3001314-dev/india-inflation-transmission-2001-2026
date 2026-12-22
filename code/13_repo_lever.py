"""Stage 6a: what each policy lever is linked to in this data (local projections, HAC).
Repo: monthly LP of repo_d12 (12-month change, pp) on CPI, IP growth, USD/INR y/y, reserves y/y; quarterly LP on real GDP y/y and bank credit y/y.
Controls: two lags of the outcome, Brent y/y, Fed 12m change. Sample: full; also post-2014 (inflation targeting era, flexible IT formally 2016).
Association only: the repo is set in response to inflation, so the sign can be biased (reverse causality)."""
import numpy as np, pandas as pd, statsmodels.api as sm
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
m = pd.read_pickle(WORKDIR + 'monthly.pkl'); q = pd.read_pickle(WORKDIR + 'quarterly.pkl')
O = OUTDIR + 'policy/stats/'
q['repo_d4'] = q.repo - q.repo.shift(4); q['brent_q'] = q.brent_yoy; q['fed_d4'] = q.fedfunds - q.fedfunds.shift(4)
rows = []
def lp(df, y, x, ctrl, h, start=None, lvl=True):
    d = pd.DataFrame({'dy': (df[y].shift(-h) - df[y].shift(1)) if lvl else df[y].shift(-h), 'x': df[x], 'y1': df[y].shift(1), 'y2': df[y].shift(2)})
    for c in ctrl: d[c] = df[c]
    if start: d = d[d.index >= start]
    d = d.dropna(); r = sm.OLS(d.dy, sm.add_constant(d.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
    b, se = r.params['x'], r.bse['x']; return dict(beta=b, lo=b - 1.96 * se, hi=b + 1.96 * se, p=r.pvalues['x'], n=int(r.nobs), first=str(d.index.min()), last=str(d.index.max()))
for start, lab in [(None, 'full'), ('2014-01', 'post2014')]:
    for y, nm in [('in_cpi', 'CPI inflation'), ('ip_yoy', 'Industrial production growth'), ('usdinr_yoy', 'USD/INR y/y'), ('reserves_yoy', 'Reserves y/y')]:
        for h in [3, 6, 12, 24]:
            r = lp(m, y, 'repo_d12', ['brent_yoy', 'fed_d12'], h, pd.Period(start, 'M') if start else None); rows.append(dict(lever='Repo +1 pp', outcome=nm, freq='monthly', sample=lab, h_months=h, **r))
    for y, nm in [('rgdp_yoy', 'Real GDP growth'), ('credit_yoy', 'Bank credit growth'), ('in_cpi', 'CPI inflation (quarterly)')]:
        for hq in [1, 2, 4, 8]:
            r = lp(q, y, 'repo_d4', ['brent_q', 'fed_d4'], hq, pd.Period(start, 'Q') if start else None); rows.append(dict(lever='Repo +1 pp', outcome=nm, freq='quarterly', sample=lab, h_months=3 * hq, **r))
R = pd.DataFrame(rows)
# expected signs for a rate rise: CPI -, IP -, GDP -, credit -, USD/INR - (rupee stronger), reserves ?
exp = {'CPI inflation': -1, 'CPI inflation (quarterly)': -1, 'Industrial production growth': -1, 'Real GDP growth': -1, 'Bank credit growth': -1, 'USD/INR y/y': -1, 'Reserves y/y': 0}
def grade(r):
    s = exp[r.outcome]; sig = r.lo * r.hi > 0
    if s == 0: return 'No prior sign' + (' (CI excludes 0)' if sig else '')
    if sig and np.sign(r.beta) == s: return 'Expected sign, CI excludes 0'
    if sig: return 'Wrong sign, CI excludes 0 (reverse causality likely)'
    return 'CI includes 0'
R['reading'] = R.apply(grade, axis=1); R.to_csv(O + 'repo_lever_lp.csv', index=False)
pd.set_option('display.width', 220); print(R[['outcome', 'sample', 'h_months', 'beta', 'lo', 'hi', 'p', 'n', 'reading']].round(3).to_string())
