# Seesaw slide inputs: correlation at peak lag and effect of a typical (1 SD) move, per factor, on India CPI
import pandas as pd, numpy as np
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
m=pd.read_pickle(WORKDIR + 'monthly.pkl'); q=pd.read_pickle(WORKDIR + 'quarterly.pkl'); a=pd.read_pickle(WORKDIR + 'annual.pkl')
F=pd.read_csv(OUTDIR + 'stats/factor_summary.csv').set_index('factor')
X={'F01_brent':(m.brent_yoy,m.in_cpi,1),'F02_global_food':(m.global_food_yoy,m.in_cpi,1),'F03_usdinr':(m.usdinr_yoy,m.in_cpi,1),
   'F04_repo':(m.repo_d12,m.in_cpi,1),'F05_fed':(m.fed_d12,m.in_cpi,1),'F06_domestic_food':(m.in_food_cpi,m.in_cpi,1),
   'F07_fpi_equity':(m.fpi_eq/1000,m.in_cpi,1),'F09_current_account':(q.cad_pct_gdp,q.in_cpi,3),'F10_bank_credit':(q.credit_yoy,q.in_cpi,3),
   'F13_freight':(m.freight_yoy,m.in_cpi,1),'F14_m3':(m.m3_yoy,m.in_cpi,1),'F12_monsoon':(a.monsoon_pct_lpa,a.in_cpi,12)}
rows=[]
for f,(x,y,step) in X.items():
    r=F.loc[f]; lag=int(round(r.peak_lag_months/step))
    d=pd.concat([x,y.shift(-lag)],axis=1).dropna()
    rho=d.corr().iloc[0,1]; sd=x.loc[d.index].std()
    eff=r.beta_peak*sd
    rows.append(dict(factor=f,name=r['name'],grade=r.classification,peak_lag_months=r.peak_lag_months,n=len(d),corr_at_peak_lag=rho,
        sd_move=sd,beta_peak=r.beta_peak,effect_pp_1sd=eff,effect_lo=r.ci_lo*sd,effect_hi=r.ci_hi*sd,unit=r.unit))
R=pd.DataFrame(rows).sort_values('effect_pp_1sd')
R.to_csv(OUTDIR + 'policy/stats/seesaw_factors.csv',index=False)
pd.set_option('display.width',250); print(R[['name','grade','peak_lag_months','n','corr_at_peak_lag','sd_move','beta_peak','effect_pp_1sd','effect_lo','effect_hi']].round(3).to_string())
