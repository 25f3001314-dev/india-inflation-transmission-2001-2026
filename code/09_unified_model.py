"""Stage 3-4: Unified model. Joint local projections (h = 3, 6, 12, 24) of India CPI inflation on all monthly factors at once,
VIF, Ridge/Lasso (time-series CV), Shapley (LMG) R² shares, standardized betas, unified inflation impact index,
actual vs predicted (in-sample and expanding-window out-of-sample vs AR benchmark, DM test), VAR impulse responses,
break tests (2014, 2020), rolling 10-year coefficients. Missing data are never filled."""
import os, sys, itertools, warnings, pickle, math, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
warnings.filterwarnings('ignore')
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.api import VAR
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from scipy import stats
OUT = OUTDIR + 'unified/'
m = pd.read_pickle(WORKDIR + 'monthly.pkl'); q = pd.read_pickle(WORKDIR + 'quarterly.pkl')
F = {'brent_yoy': 'Brent crude (% y/y)', 'global_food_yoy': 'Global food prices (% y/y)', 'usdinr_yoy': 'USD/INR (% y/y)', 'repo_d12': 'RBI repo (12-m change, pp)',
     'fed_d12': 'US Fed rate (12-m change, pp)', 'freight_yoy': 'Freight costs (% y/y)', 'reserves_yoy': 'Forex reserves (% y/y)'}
CTRL = {'brent_yoy': 'None (global price)', 'global_food_yoy': 'Partial (govt: stocks, trade policy)', 'usdinr_yoy': 'Partial (RBI: FX intervention)', 'repo_d12': 'High (RBI instrument)',
        'fed_d12': 'None (US decision)', 'freight_yoy': 'None (global)', 'reserves_yoy': 'Partial (RBI)'}
y = m.in_cpi; X0 = m[list(F)]
D0 = pd.concat([y.rename('cpi'), X0], axis=1).dropna()
print('common sample', D0.index.min(), D0.index.max(), len(D0))
# ---------- VIF ----------
Z = (D0[list(F)] - D0[list(F)].mean()) / D0[list(F)].std()
VIF = pd.DataFrame({'factor': list(F), 'vif': [variance_inflation_factor(sm.add_constant(Z).values, i + 1) for i in range(len(F))]})
print(VIF.round(2).to_string())
# ---------- joint LP ----------
def joint_lp(h, data=None, cols=list(F)):
    d = (data if data is not None else m)
    Dh = pd.DataFrame({'dy': d.in_cpi.shift(-h) - d.in_cpi.shift(1), 'y1': d.in_cpi.shift(1), 'y2': d.in_cpi.shift(2)})
    for c in cols: Dh[c] = d[c]
    Dh = Dh.dropna(); r = sm.OLS(Dh.dy, sm.add_constant(Dh.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
    return r, Dh
H = [3, 6, 12, 24]; LP = []; RES = {}
for h in H:
    r, Dh = joint_lp(h); RES[h] = (r, Dh)
    for c in F:
        sx = Dh[c].std(); sy = Dh.dy.std()
        LP.append(dict(h=h, factor=c, beta=r.params[c], se=r.bse[c], lo=r.conf_int().loc[c, 0], hi=r.conf_int().loc[c, 1], p=r.pvalues[c], sd_x=sx, sd_dy=sy,
                       std_beta=r.params[c] * sx / sy, one_sd_effect_pp=r.params[c] * sx, n=int(r.nobs), r2=r.rsquared))
LP = pd.DataFrame(LP)
from statsmodels.stats.multitest import multipletests
LP['q_bh'] = np.nan
for c in F:
    i = LP.factor == c; LP.loc[i, 'q_bh'] = multipletests(LP.loc[i, 'p'], method='fdr_bh')[1]
EXP = {'brent_yoy': 1, 'global_food_yoy': 1, 'usdinr_yoy': 1, 'repo_d12': -1, 'fed_d12': None, 'freight_yoy': 1, 'reserves_yoy': None}
def grade(c):
    g = LP[LP.factor == c]; s = g[g.q_bh < 0.05]
    if len(s):
        if EXP[c] and np.sign(s.beta).iloc[0] != EXP[c] and (np.sign(s.beta) != EXP[c]).all(): return 'Unsupported / Incorrect', 'significant with the opposite sign'
        return ('Reliable', '') if len(s) >= 2 else ('Weak / Uncertain', 'one horizon after BH')
    r_ = g[g.p < 0.05]
    if len(r_):
        if EXP[c] and (np.sign(r_.beta) != EXP[c]).all(): return 'Unsupported / Incorrect', 'only significant with the opposite sign, before BH'
        return 'Weak / Uncertain', 'only before BH correction'
    return 'Unsupported / Incorrect', 'no horizon significant in the joint model'
print(LP[['h', 'factor', 'beta', 'lo', 'hi', 'p', 'q_bh', 'std_beta', 'r2']].round(3).to_string())
# ---------- Ridge / Lasso at h=12 ----------
r12, D12 = RES[12]; Xs = StandardScaler().fit_transform(D12[['y1', 'y2'] + list(F)]); ys = D12.dy.values
tscv = TimeSeriesSplit(n_splits=5)
ridge = RidgeCV(alphas=np.logspace(-2, 4, 60), cv=tscv).fit(Xs, ys); lasso = LassoCV(cv=tscv, random_state=0, max_iter=20000).fit(Xs, ys)
SH = pd.DataFrame({'factor': list(F), 'ridge_std_coef': ridge.coef_[2:], 'lasso_std_coef': lasso.coef_[2:]}); SH['lasso_kept'] = SH.lasso_std_coef.abs() > 1e-6
print('ridge alpha', ridge.alpha_, 'lasso alpha', lasso.alpha_); print(SH.round(3).to_string())
# ---------- Shapley / LMG R² shares at h=12 (factors only, controls always in) ----------
def r2(cols):
    Xc = sm.add_constant(D12[['y1', 'y2'] + list(cols)]); return sm.OLS(D12.dy, Xc).fit().rsquared
base = r2([]); fl = list(F); k = len(fl); shap = {}
for c in fl:
    others = [o for o in fl if o != c]; v = 0
    for s in range(k):
        for S in itertools.combinations(others, s):
            w = math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
            v += w * (r2(list(S) + [c]) - r2(list(S)))
    shap[c] = v
tot = sum(shap.values()); SHP = pd.DataFrame({'factor': fl, 'shapley_r2': [shap[c] for c in fl]}); SHP['share_of_factor_r2'] = SHP.shapley_r2 / tot
print('R2 controls only', round(base, 3), 'full', round(r2(fl), 3)); print(SHP.round(3).to_string())
# ---------- Unified index (h=12): contributions of each factor to predicted 12-m change ----------
CON = pd.DataFrame({c: r12.params[c] * (D12[c] - D12[c].mean()) for c in F}, index=D12.index)
CON['unified_index'] = CON.sum(axis=1)
# ---------- actual vs predicted CPI (h=12): predicted CPI(t+12) = CPI(t-1) + fitted change ----------
pred_in = D12.y1 + r12.fittedvalues; act = m.in_cpi.shift(-12).reindex(D12.index)
# expanding-window OOS from 2012-01 (origin t, forecast CPI t+12) vs AR benchmark (same equation without factors)
oos = []
idx = D12.index
for t in idx[idx >= pd.Period('2012-01', 'M')]:
    tr = D12.loc[: t - 12]  # only rows whose target is already observed by time t
    if len(tr) < 60: continue
    full = sm.OLS(tr.dy, sm.add_constant(tr.drop(columns='dy'))).fit(); ar = sm.OLS(tr.dy, sm.add_constant(tr[['y1', 'y2']])).fit()
    xr = sm.add_constant(D12.drop(columns='dy'), has_constant='add').loc[[t]]
    pf = float(full.predict(xr).iloc[0]); pa = float(ar.predict(xr[['const', 'y1', 'y2']]).iloc[0])
    oos.append(dict(origin=t, target=t + 12, actual=float(act.loc[t]), model=float(D12.y1.loc[t] + pf), ar=float(D12.y1.loc[t] + pa), rw=float(D12.y1.loc[t])))
OOS = pd.DataFrame(oos).dropna()
e1 = OOS.actual - OOS.model; e2 = OOS.actual - OOS.ar; e3 = OOS.actual - OOS.rw
def dm(a, b, h=12):
    d = a ** 2 - b ** 2; n = len(d); g = [np.mean((d - d.mean())[k:] * (d - d.mean())[:n - k]) if k else np.var(d) for k in range(h)]
    v = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h)); s = d.mean() / np.sqrt(v / n); return s, 2 * stats.norm.sf(abs(s))
dm_ar = dm(e1.values, e2.values); dm_rw = dm(e1.values, e3.values)
OSUM = dict(n=len(OOS), rmse_model=np.sqrt((e1 ** 2).mean()), rmse_ar=np.sqrt((e2 ** 2).mean()), rmse_rw=np.sqrt((e3 ** 2).mean()), dm_vs_ar=dm_ar[0], p_vs_ar=dm_ar[1], dm_vs_rw=dm_rw[0], p_vs_rw=dm_rw[1])
print(OSUM)
# ---------- breaks (h=12): coefficient change after 2014-01 and 2020-01 (joint Wald on interactions) ----------
BRK = []
for when in ['2014-01', '2020-01']:
    d = D12.copy(); post = (d.index >= pd.Period(when, 'M')).astype(float); Xb = d.drop(columns='dy').copy()
    for c in F: Xb[c + '_post'] = Xb[c] * post
    Xb['post'] = post; rb = sm.OLS(d.dy, sm.add_constant(Xb)).fit(cov_type='HAC', cov_kwds={'maxlags': 13})
    R = np.zeros((len(F), len(rb.params))); names = list(rb.params.index)
    for i, c in enumerate(F): R[i, names.index(c + '_post')] = 1
    w = rb.wald_test(R, scalar=True); BRK.append(dict(break_at=when, wald_stat=float(w.statistic), p=float(w.pvalue), df=len(F)))
BRK = pd.DataFrame(BRK); print(BRK)
# ---------- rolling 10-year (120 m) coefficients at h=12 ----------
ROLL = []
for end in range(120, len(D12) + 1, 3):
    d = D12.iloc[end - 120:end]; rr = sm.OLS(d.dy, sm.add_constant(d.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': 13})
    for c in F: ROLL.append(dict(end=d.index[-1], factor=c, beta=rr.params[c], lo=rr.conf_int().loc[c, 0], hi=rr.conf_int().loc[c, 1]))
ROLL = pd.DataFrame(ROLL)
# ---------- VAR + IRF ----------
V = m[['brent_yoy', 'global_food_yoy', 'usdinr_yoy', 'repo_d12', 'in_cpi']].dropna()
sel = VAR(V).select_order(12); p_aic = max(1, sel.aic); vres = VAR(V).fit(p_aic)
irf = vres.irf(24); err = irf.errband_mc(orth=True, repl=500, signif=0.05, seed=1)
IRF = []
for j, c in enumerate(V.columns[:-1]):
    for hh in range(25): IRF.append(dict(shock=c, h=hh, irf=irf.orth_irfs[hh, 4, j], lo=err[0][hh, 4, j], hi=err[1][hh, 4, j], shock_sd=np.sqrt(vres.sigma_u.values[j, j])))
IRF = pd.DataFrame(IRF); print('VAR lag', p_aic, 'stable', vres.is_stable())
# ---------- quarterly unified model with CAD and credit (h = 4 quarters) ----------
QF = {'cad_pct_gdp': 'Current account balance (% GDP)', 'credit_yoy': 'Bank credit (% y/y)', 'brent_yoy': 'Brent (% y/y)', 'usdinr_yoy': 'USD/INR (% y/y)', 'repo': 'RBI repo (level)'}
Dq = pd.DataFrame({'dy': q.in_cpi.shift(-4) - q.in_cpi.shift(1), 'y1': q.in_cpi.shift(1)})
for c in QF: Dq[c] = q[c]
Dq = Dq.dropna(); rq = sm.OLS(Dq.dy, sm.add_constant(Dq.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
QT = pd.DataFrame({'factor': list(QF), 'beta': [rq.params[c] for c in QF], 'lo': [rq.conf_int().loc[c, 0] for c in QF], 'hi': [rq.conf_int().loc[c, 1] for c in QF], 'p': [rq.pvalues[c] for c in QF],
                   'std_beta': [rq.params[c] * Dq[c].std() / Dq.dy.std() for c in QF]})
QT['n'] = int(rq.nobs); QT['sample'] = f'{Dq.index.min()} to {Dq.index.max()}'; QT['r2'] = rq.rsquared
print(QT.round(3).to_string())
# ---------- factor scorecard ----------
SC = []
for c in F:
    g12 = LP[(LP.factor == c) & (LP.h == 12)].iloc[0]; gg = LP[LP.factor == c]; best = gg.loc[gg.p.idxmin()]
    gr, why = grade(c)
    SC.append(dict(factor=c, name=F[c], marginal_effect_12m=g12.beta, ci_lo_12m=g12.lo, ci_hi_12m=g12.hi, p_12m=g12.p, std_beta_12m=g12.std_beta, one_sd_effect_pp_12m=g12.one_sd_effect_pp,
        strongest_horizon=int(best.h), beta_at_strongest=best.beta, q_bh_at_strongest=best.q_bh, direction=('raises CPI' if g12.beta > 0 else 'lowers CPI'),
        shapley_share=float(SHP.set_index('factor').share_of_factor_r2[c]), vif=float(VIF.set_index('factor').vif[c]), lasso_kept=bool(SH.set_index('factor').lasso_kept[c]),
        reliability=gr, reliability_note=why, control_capacity=CTRL[c]))
SC = pd.DataFrame(SC)
print(SC[['factor', 'marginal_effect_12m', 'ci_lo_12m', 'ci_hi_12m', 'std_beta_12m', 'one_sd_effect_pp_12m', 'strongest_horizon', 'shapley_share', 'vif', 'lasso_kept', 'reliability']].round(3).to_string())
pickle.dump(dict(F=F, CTRL=CTRL, VIF=VIF, LP=LP, SH=SH, SHP=SHP, CON=CON, pred_in=pred_in, act=act, OOS=OOS, OSUM=OSUM, BRK=BRK, ROLL=ROLL, IRF=IRF, p_aic=p_aic, QT=QT, SC=SC,
                 ridge_alpha=ridge.alpha_, lasso_alpha=lasso.alpha_, r2_ctrl=base, r2_full=r2(fl), sample=(str(D12.index.min()), str(D12.index.max()), len(D12))), open(WORKDIR + 'unified.pkl', 'wb'))
for nm, df in [('vif', VIF), ('joint_lp_by_horizon', LP), ('ridge_lasso', SH), ('shapley_r2', SHP), ('unified_index_contributions', CON.reset_index().astype({'index': str})), ('oos_forecasts', OOS.astype({'origin': str, 'target': str})),
               ('break_tests', BRK), ('rolling_coefficients', ROLL.astype({'end': str})), ('var_irf_cpi', IRF), ('quarterly_model', QT), ('factor_scorecard', SC)]:
    df.to_csv(OUT + f'stats/{nm}.csv', index=False)
pd.DataFrame([OSUM]).to_csv(OUT + 'stats/oos_summary.csv', index=False)
