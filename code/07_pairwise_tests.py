"""Stage 2: the 15 versus comparisons from the case brief.
Each available pair: Pearson/Spearman (autocorrelation-adjusted p), lead-lag cross-correlation with BH correction,
Granger causality both directions (VAR, AIC lag), moving-block bootstrap 95% CI, rolling correlation stability,
ADF stationarity, Engle-Granger cointegration (level pairs), break test at 2020. Missing data are never filled."""
import os, sys, warnings, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
from stats_tools import corr_eff
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.api import VAR
from statsmodels.stats.multitest import multipletests
import textwrap
import matplotlib.dates as mdates
def datefmt(ax):
    loc = mdates.AutoDateLocator(maxticks=7); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
OUT = OUTDIR + 'pairwise/'; G = OUT + 'graphs/'; os.makedirs(G, exist_ok=True)
m = pd.read_pickle(WORKDIR + 'monthly.pkl'); q = pd.read_pickle(WORKDIR + 'quarterly.pkl'); a = pd.read_pickle(WORKDIR + 'annual.pkl')
ts = lambda s: s.index.to_timestamp()
rng = np.random.default_rng(42)
CPI_SRC = 'CPI: OECD MEI (CPI-IW based) to 2017, RBI CPI-C 2018-2025, MOSPI base-2024 in 2026'

def adf_p(s):
    s = s.dropna()
    try: return adfuller(s, autolag='AIC')[1]
    except Exception: return np.nan

def block_boot_r(x, y, block, reps=2000):
    d = pd.concat([x, y], axis=1).dropna().values; n = len(d)
    if n < 2 * block: return (np.nan, np.nan)
    nb = int(np.ceil(n / block)); out = []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, nb); idx = np.concatenate([np.arange(s0, s0 + block) for s0 in st])[:n]
        b = d[idx]; out.append(np.corrcoef(b[:, 0], b[:, 1])[0, 1])
    return tuple(np.nanpercentile(out, [2.5, 97.5]))

def xcorr(x, y, K):
    """k > 0: x leads y by k periods; k < 0: y leads x."""
    rows = []
    for k in range(-K, K + 1):
        c = corr_eff(x.shift(k), y)
        rows.append(dict(k=k, r=c['r'], p_eff=c['p_eff'], n=c['n'], n_eff=c['n_eff']))
    X = pd.DataFrame(rows); ok = X.p_eff.notna(); X['q_bh'] = np.nan
    X.loc[ok, 'q_bh'] = multipletests(X.loc[ok, 'p_eff'], method='fdr_bh')[1]
    return X

def granger(x, y, maxlag):
    d = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
    for c in ['x', 'y']:
        if adf_p(d[c]) > 0.05: d[c] = d[c].diff()
    d = d.dropna()
    try:
        p = max(1, VAR(d).select_order(maxlag).aic); f = VAR(d).fit(p)
        return f.test_causality('y', 'x', kind='f').pvalue, f.test_causality('x', 'y', kind='f').pvalue, p
    except Exception: return np.nan, np.nan, np.nan

def rolling_share(x, y, win, sign):
    d = pd.concat([x, y], axis=1).dropna()
    rr = d.iloc[:, 0].rolling(win).corr(d.iloc[:, 1]).dropna()
    return rr, (np.mean(np.sign(rr) == sign) if len(rr) and sign else np.nan)

def break_p(x, y, when):
    d = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
    post = (d.index >= pd.Period(when, freq=d.index.freq)).astype(float)
    if post.sum() < 8 or (1 - post).sum() < 8: return np.nan
    X = sm.add_constant(pd.DataFrame({'x': d.x, 'post': post, 'x_post': d.x * post}, index=d.index))
    r = sm.OLS(d.y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 6})
    return r.pvalues['x_post']

ROWS, XC = [], []
def classify(peak, boot, share, sign, g_xy):
    if sign is None:
        return ('Reliable' if peak.q_bh < 0.05 else 'Weak / Uncertain' if peak.p_eff < 0.05 else 'Unsupported / Incorrect'), 'no expected sign set'
    right = np.sign(peak.r) == sign
    if peak.q_bh < 0.05 and not right: return 'Unsupported / Incorrect', 'significant but opposite to the expected sign'
    if peak.q_bh < 0.05 and right and boot[0] * boot[1] > 0 and (np.isnan(share) or share >= 0.6):
        return 'Reliable', ''
    if right and (peak.p_eff < 0.05 or g_xy < 0.05 or boot[0] * boot[1] > 0):
        why = []
        if peak.q_bh >= 0.05: why.append('not significant after BH correction')
        if g_xy >= 0.05: why.append('Granger x → y not significant')
        if not (boot[0] * boot[1] > 0): why.append('bootstrap CI includes 0')
        if not np.isnan(share) and share < 0.6: why.append(f'sign stable in only {share:.0%} of rolling windows')
        return 'Weak / Uncertain', '; '.join(why) or 'only one test supports it'
    return 'Unsupported / Incorrect', 'no test significant with the expected sign'

def pair(vid, title, x, y, xl, yl, xunit, yunit, freq, K, sign, expl, src, caveat, levels=None, block=12, win=36, unit='months', step=1):
    d = pd.concat([x, y], axis=1).dropna(); per = f'{d.index.min()} to {d.index.max()}'
    c0 = corr_eff(x, y); X = xcorr(x, y, K); X.insert(0, 'pair', vid)
    lead = X[X.k >= 0]
    sigl = lead[(lead.q_bh < 0.05)]
    peak = (sigl.loc[sigl.r.abs().idxmax()] if len(sigl) else lead.loc[lead.r.abs().idxmax()])
    kp = int(peak.k); boot = block_boot_r(x.shift(kp), y, block)
    gxy, gyx, glag = granger(x, y, 12 if freq == 'Monthly' else 4)
    rr, share = rolling_share(x.shift(kp), y, win, sign)
    adx, ady = adf_p(x), adf_p(y)
    coi = coint(*[s for s in [pd.concat(levels, axis=1).dropna().iloc[:, 0], pd.concat(levels, axis=1).dropna().iloc[:, 1]]])[1] if levels else np.nan
    bp = break_p(x.shift(kp), y, '2020-01' if freq == 'Monthly' else '2020Q1')
    rel, why = classify(peak, boot, share, sign, gxy)
    sl = stats.linregress(*pd.concat([x.shift(kp), y], axis=1).dropna().values.T)
    # ---------------- figure ----------------
    fig = plt.figure(figsize=(W, H)); header(fig, title, f'{xl} vs {yl}  |  sample {per}  |  frequency: {freq}')
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.98, top=0.83, bottom=0.25, width_ratios=[1.2, 1.2, 0.8], hspace=0.45, wspace=0.3)
    a1 = fig.add_subplot(gs[0, 0]); a1.plot(ts(d.iloc[:, 0]), d.iloc[:, 0], color=NAVY, lw=1.3); a1.set_ylabel(xunit, color=NAVY, fontsize=9)
    a1b = a1.twinx(); a1b.plot(ts(d.iloc[:, 1]), d.iloc[:, 1], color=ORANGE, lw=1.3); a1b.set_ylabel(yunit, color=ORANGE, fontsize=9); a1b.spines['right'].set_visible(True)
    a1.set_title('Both series over time', loc='left', fontsize=10); datefmt(a1)
    a1.plot([], [], color=NAVY, label=xl.split('(')[0].strip()); a1.plot([], [], color=ORANGE, label=yl.split('(')[0].strip()); a1.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    a2 = fig.add_subplot(gs[1, 0]); dd = pd.concat([x.shift(kp), y], axis=1).dropna()
    a2.scatter(dd.iloc[:, 0], dd.iloc[:, 1], s=10, color=NAVY, alpha=.45, lw=0)
    xx = np.linspace(dd.iloc[:, 0].min(), dd.iloc[:, 0].max(), 50); a2.plot(xx, sl.intercept + sl.slope * xx, color=ORANGE, lw=1.8)
    a2.set_xlabel(xl + (f', {kp} {unit[:-1] if kp == 1 else unit} earlier' if kp else ''), fontsize=9); a2.set_ylabel(yl, fontsize=9)
    a2.set_title(f'Scatter at peak lag: slope {sl.slope:+.3f} (95% CI {sl.slope - 1.96 * sl.stderr:+.3f} to {sl.slope + 1.96 * sl.stderr:+.3f})', loc='left', fontsize=10)
    a3 = fig.add_subplot(gs[0, 1]); kk = X.k * step; sig = X.q_bh < 0.05
    a3.bar(kk[~sig], X.r[~sig], width=0.8 * step, color=LIGHT); a3.bar(kk[sig], X.r[sig], width=0.8 * step, color=NAVY)
    a3.axhline(0, color='#555', lw=.8); a3.axvline(0, color=GRAY, lw=.8, ls=':')
    a3.set_title('Lead-lag correlation (dark = significant after BH)', loc='left', fontsize=10)
    a3.set_xlabel(f'← {yl.split("(")[0].strip()} leads   |   {xl.split("(")[0].strip()} leads →  (months)', fontsize=8.5)
    a4 = fig.add_subplot(gs[1, 1]); a4.plot(ts(rr), rr, color=NAVY, lw=1.3); a4.axhline(0, color='#555', lw=.8); a4.set_ylim(-1.05, 1.05); datefmt(a4)
    a4.set_title(f'Rolling {win}-{"month" if freq == "Monthly" else "quarter"} correlation' + (f': expected sign in {share:.0%} of windows' if not np.isnan(share) else ''), loc='left', fontsize=10)
    a5 = fig.add_subplot(gs[:, 2]); a5.axis('off'); y0 = 0.99
    L = [('Pearson r / Spearman ρ (same period)', f'{c0["r"]:+.2f} / {c0["rho"]:+.2f}'), ('p (autocorr.-adjusted)', f'{c0["p_eff"]:.3f}  (n_eff {c0["n_eff"]:.0f} of {c0["n"]})'),
         ('Peak lead of x', f'{kp * step} months, r {peak.r:+.2f}, BH q {peak.q_bh:.3f}'), ('Block-bootstrap 95% CI of r', f'{boot[0]:+.2f} to {boot[1]:+.2f}'),
         ('Granger x → y / y → x', f'p {gxy:.3f} / {gyx:.3f}  (lag {glag:.0f})'), ('ADF p (x, y)', f'{adx:.3f}, {ady:.3f}'),
         ('Cointegration (levels)', f'p {coi:.3f}' if levels else 'not applicable'), ('Change after 2020 (slope)', f'p {bp:.3f}' if not np.isnan(bp) else 'not testable'),
         ('Expected sign', expl), ('Classification', rel)]
    for k_, v in L:
        a5.text(0, y0, k_, fontsize=9, color='#666', transform=a5.transAxes, va='top')
        a5.text(0, y0 - 0.042, v, fontsize=10.5, color=('#b00' if k_ == 'Classification' and rel.startswith('Unsup') else '#111'), fontweight='bold' if k_ == 'Classification' else 'normal', transform=a5.transAxes, va='top')
        y0 -= 0.099
    when = 'in the same period' if kp == 0 else f'when {xl.split("(")[0].strip()} leads by {kp * step} months'
    gtxt = f'Granger test runs both ways (p {gxy:.3f} and {gyx:.3f}), so the link is two-way' if (gxy < 0.05 and gyx < 0.05) else f'Granger x → y p = {gxy:.3f}'
    tk = (f'{rel}' + (f' ({why})' if why else '') + f'. Peak correlation {peak.r:+.2f} {when}; {gtxt}. {caveat}')
    footer(fig, tk, f'Source: {src}. Tests: Pearson/Spearman with effective sample size; lead-lag correlations with Benjamini-Hochberg correction; Granger F-test in a VAR (AIC lag, differenced if non-stationary); moving-block bootstrap ({block} {unit}). Association, not causation.')
    save(fig, G + vid)
    XC.append(X)
    ROWS.append(dict(pair=vid, comparison=title, x=xl, y=yl, freq=freq, sample=per, n=c0['n'], pearson_r=c0['r'], spearman=c0['rho'], p_eff=c0['p_eff'], n_eff=c0['n_eff'],
        peak_lead_months=kp * step, peak_r=peak.r, peak_q_bh=peak.q_bh, boot_lo=boot[0], boot_hi=boot[1], slope_at_peak=sl.slope, slope_lo=sl.slope - 1.96 * sl.stderr, slope_hi=sl.slope + 1.96 * sl.stderr,
        granger_x_to_y_p=gxy, granger_y_to_x_p=gyx, granger_lag=glag, adf_p_x=adx, adf_p_y=ady, coint_p=coi, break2020_p=bp, rolling_sign_share=share,
        expected_sign=expl, classification=rel, reason=why, source=src))

def not_available(vid, title, missing, have, need):
    fig = plt.figure(figsize=(W, H)); header(fig, title, 'Status: Not Available')
    fig.text(0.06, 0.70, f'{missing} could not be retrieved for this study, so this comparison cannot be tested.', fontsize=16, color='#111')
    fig.text(0.06, 0.60, f'• Available side: {have}.\n• No value has been estimated, interpolated or copied from another series.\n• Needed to run this test: {need}.', fontsize=13, color='#333', va='top', linespacing=1.8)
    footer(fig, f'{title}: Not Available. Any claim about this link is Unsupported until the missing data are added.', 'Data search: FRED, RBI DBIE/Handbook, NSDL, PPAC (attempts).')
    save(fig, G + vid)
    ROWS.append(dict(pair=vid, comparison=title, classification='Not Available', reason=f'{missing} not available', source='—'))

pct = lambda s: 100 * np.log(s).diff()
# 1-15 in the order of the brief
pair('V01_fed_vs_repo', 'US Fed rate versus RBI repo rate', m.fed_d12, m.repo_d12, 'US Fed rate (12-m change, pp)', 'RBI repo (12-m change, pp)', 'pp', 'pp', 'Monthly', 24, +1, 'positive (RBI follows Fed)',
     'FRED FEDFUNDS; RBI policy announcements', 'RBI also reacts to Indian inflation, so co-movement is not proof that RBI follows the Fed.', levels=[m.fedfunds, m.repo])
pair('V02_fed_vs_fpi_equity', 'US Fed rate versus FPI equity flows', m.fed_d12, m.fpi_eq / 1000, 'US Fed rate (12-m change, pp)', "FPI equity net flow (₹ '000 cr/month)", 'pp', "₹ '000 cr", 'Monthly', 12, -1, 'negative (Fed up → outflows)',
     'FRED FEDFUNDS; RBI Handbook (NSDL data)', 'Only 75 months (2019-2025).', block=6, win=24)
not_available('V03_fed_vs_fpi_debt', 'US Fed rate versus FPI debt flows', 'Monthly FPI debt-flow data', 'US Fed funds rate, 2000-2026 (FRED)', 'NSDL monthly debt net investment (₹ crore)')
pair('V04_dxy_vs_usdinr', 'Dollar index versus USD/INR', m.dxy_yoy, m.usdinr_yoy, 'Dollar index (% y/y)', 'USD/INR (% y/y, up = weaker rupee)', '% y/y', '% y/y', 'Monthly', 24, +1, 'positive (strong dollar → weak rupee)',
     'FRED DTWEXBGS, EXINUS', 'Broad dollar index starts in 2006.', levels=[np.log(m.dxy_broad), np.log(m.usdinr)])
pair('V05_fpi_vs_usdinr', 'FPI equity flows versus USD/INR', m.fpi_eq / 1000, pct(m.usdinr), "FPI equity net flow (₹ '000 cr/month)", 'USD/INR (% change m/m)', "₹ '000 cr", '% m/m', 'Monthly', 12, -1, 'negative (outflow → weaker rupee)',
     'RBI Handbook (NSDL data); FRED EXINUS', 'Only 75 months; debt flows Not Available.', block=6, win=24)
pair('V06_reserves_vs_usdinr', 'Forex reserves versus USD/INR', m.reserves_yoy, m.usdinr_yoy, 'Forex reserves (% y/y, USD)', 'USD/INR (% y/y)', '% y/y', '% y/y', 'Monthly', 24, -1, 'negative (reserves fall when rupee weakens)',
     'RBI/IMF reserves (FRED TRESEGINM052N series); FRED EXINUS', 'Reserves fall partly because RBI sells dollars to support the rupee (two-way link).')
pair('V07_brent_vs_cpi', 'Brent crude versus India CPI', m.brent_yoy, m.in_cpi, 'Brent (% y/y, USD)', 'India CPI inflation (% y/y)', '% y/y', '% y/y', 'Monthly', 24, +1, 'positive (oil up → CPI up)',
     'FRED/EIA Brent; ' + CPI_SRC, 'CPI series changes base in 2018 and 2026.')
not_available('V08_brent_vs_retail_fuel', 'Brent crude versus retail fuel prices', 'A monthly retail petrol/diesel price series', 'Brent, 2000-2026 (FRED)', 'PPAC monthly retail selling prices (Delhi), 2001-2026')
pair('V09_global_vs_india_food', 'Global food prices versus Indian food inflation', m.global_food_yoy, m.in_food_cpi, 'World food price index (% y/y)', 'India food inflation (% y/y)', '% y/y', '% y/y', 'Monthly', 24, +1, 'positive',
     'FRED/IMF PFOODINDEXM; RBI/MOSPI food CPI', 'India food inflation series starts in 2014; India trades little food.')
# V10 monsoon vs food inflation (annual)
d10 = pd.DataFrame({'monsoon': a.monsoon_pct_lpa, 'food_same': a.in_food_cpi, 'food_next': a.in_food_cpi.shift(-1), 'cpi_next': a.in_cpi.shift(-1)})
R10 = []
for tgt, lab in [('food_same', 'Food inflation, same year'), ('food_next', 'Food inflation, next year'), ('cpi_next', 'CPI inflation, next year (2001+)')]:
    dd = d10[['monsoon', tgt]].dropna(); r = stats.linregress(dd.monsoon, dd[tgt]); tc = stats.t.ppf(.975, len(dd) - 2)
    R10.append(dict(target=lab, n=len(dd), r=r.rvalue, spearman=stats.spearmanr(dd.monsoon, dd[tgt])[0], slope=r.slope, lo=r.slope - tc * r.stderr, hi=r.slope + tc * r.stderr, p=r.pvalue, years=f'{int(dd.index.min())}-{int(dd.index.max())}'))
R10 = pd.DataFrame(R10)
fig = plt.figure(figsize=(W, H)); header(fig, 'Monsoon versus domestic food inflation', 'South-west monsoon (% of long-period average) vs India food inflation (annual average) | annual data only')
gs = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.83, bottom=0.25, width_ratios=[1.2, 1.2, 0.8], wspace=0.3)
for j, (tgt, clr) in enumerate([('food_same', NAVY), ('food_next', ORANGE)]):
    ax = fig.add_subplot(gs[0, j]); dd = d10[['monsoon', tgt]].dropna(); r = R10.iloc[j]
    ax.scatter(dd.monsoon, dd[tgt], color=clr, s=40)
    for yr, row in dd.iterrows(): ax.annotate(str(int(yr)), (row.monsoon, row[tgt]), fontsize=7.5, color='#666', xytext=(3, 3), textcoords='offset points')
    xx = np.linspace(dd.monsoon.min(), dd.monsoon.max(), 20); ax.plot(xx, stats.linregress(dd.monsoon, dd[tgt]).intercept + r.slope * xx, color=clr, lw=1.3)
    ax.set_xlabel('Monsoon rainfall in year t (% of LPA)'); ax.set_ylabel('Food inflation (%)'); ax.set_title(f'{r.target}: r {r.r:+.2f}, p {r.p:.2f}, n {r.n}', loc='left', fontsize=10.5)
a5 = fig.add_subplot(gs[0, 2]); a5.axis('off'); y0 = .99
for _, r in R10.iterrows():
    for k_, v in [(r.target, ''), ('  r / Spearman', f'{r.r:+.2f} / {r.spearman:+.2f}'), ('  slope per 1 pp of LPA', f'{r.slope:+.3f} pp'), ('  95% CI', f'{r.lo:+.3f} to {r.hi:+.3f}'), ('  p, n, years', f'{r.p:.3f}, {r.n}, {r.years}')]:
        a5.text(0, y0, k_ + ('  ' + v if v else ''), fontsize=9.3, fontweight='bold' if not k_.startswith('  ') else 'normal', color='#111', transform=a5.transAxes, va='top'); y0 -= 0.05
    y0 -= 0.025
rel10 = 'Weak / Uncertain' if ((R10.p < 0.05) & (R10.slope < 0)).iloc[:2].any() else 'Unsupported / Incorrect'
a5.text(0, y0, 'Classification', fontsize=9, color='#666', transform=a5.transAxes, va='top'); a5.text(0, y0 - 0.045, rel10 + ' (too few years)', fontsize=10.5, fontweight='bold', color='#b00' if rel10.startswith('Unsup') else '#111', transform=a5.transAxes, va='top')
footer(fig, f'{rel10}: with only {int(R10.n.iloc[1])} annual points (food CPI starts 2014), monsoon and food inflation show no statistically reliable link. Monthly or state rainfall would be needed for a proper test (Not Available).',
       'Source: IMD seasonal rainfall (% of LPA) as transcribed from IMD; India food CPI annual average of monthly y/y (2014+). Annual data are never repeated as monthly values. Association, not causation.')
save(fig, G + 'V10_monsoon_vs_food')
r1 = R10.iloc[1]
ROWS.append(dict(pair='V10_monsoon_vs_food', comparison='Monsoon versus domestic food inflation', x='Monsoon (% of LPA)', y='India food inflation, next year', freq='Annual', sample=r1.years, n=r1.n, pearson_r=r1.r, spearman=r1.spearman,
    p_eff=r1.p, slope_at_peak=r1.slope, slope_lo=r1.lo, slope_hi=r1.hi, expected_sign='negative (more rain → lower food inflation)', classification=rel10, reason='annual data, very few points', source='IMD; RBI/MOSPI food CPI'))
pair('V11_credit_vs_cpi', 'Bank credit growth versus CPI', q.credit_yoy, q.in_cpi, 'Bank credit (% y/y)', 'India CPI inflation (% y/y, quarterly avg)', '% y/y', '% y/y', 'Quarterly', 8, +1, 'positive (more credit → more demand)',
     'FRED CRDQINBPABIS (BIS); ' + CPI_SRC, 'Quarterly data; credit also rises because prices rise (nominal effect).', block=4, win=12, unit='quarters', step=3)
pair('V12_m3_vs_cpi', 'M3 money supply versus CPI', m.m3_yoy, m.in_cpi, 'M3 (% y/y)', 'India CPI inflation (% y/y)', '% y/y', '% y/y', 'Monthly', 24, +1, 'positive (more money → more inflation)',
     'FRED MYAGM3INM189N (IMF IFS); OECD CPI', 'M3 data end in Dec 2018.')
pair('V13_cad_vs_rupee', 'Current account deficit versus rupee depreciation', q.cad_pct_gdp, q.usdinr_yoy, 'Current account balance (% of GDP, − = deficit)', 'USD/INR (% y/y, up = weaker rupee)', '% GDP', '% y/y', 'Quarterly', 8, -1, 'negative (bigger deficit → weaker rupee)',
     'FRED INDB6BLTT02STSAQ (OECD); FRED EXINUS', 'Quarterly data to 2024Q4; both move with oil prices.', block=4, win=12, unit='quarters', step=3)
not_available('V14_fuel_tax_vs_retail_fuel', 'Fuel taxes versus retail fuel inflation', 'A monthly fuel-tax series and a retail fuel price series', 'only 4 documented excise changes (2014, 2020, 2021, 2022)', 'monthly central excise + state VAT and PPAC retail prices')
not_available('V15_freight_vs_import_prices', 'Freight costs versus import prices', 'An India import price (unit value) index', 'US deep-sea freight PPI, 2000-2026 (FRED)', 'monthly import unit value index (DGCI&S / RBI)')
S = pd.DataFrame(ROWS); XCA = pd.concat(XC)
os.makedirs(OUT + 'stats', exist_ok=True)
S.to_csv(OUT + 'stats/versus_summary.csv', index=False); XCA.to_csv(OUT + 'stats/versus_leadlag.csv', index=False); R10.to_csv(OUT + 'stats/versus_monsoon_annual.csv', index=False)
pd.set_option('display.width', 260)
print(S[['pair', 'n', 'pearson_r', 'p_eff', 'peak_lead_months', 'peak_r', 'peak_q_bh', 'boot_lo', 'boot_hi', 'granger_x_to_y_p', 'granger_y_to_x_p', 'rolling_sign_share', 'classification', 'reason']].round(3).to_string())
