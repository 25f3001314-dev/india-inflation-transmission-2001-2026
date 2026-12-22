"""Core: local projections (Jorda 2005). For each horizon h: CPI(t+h) - CPI(t-1) on all 5 factors at t, controls = 2 lags of CPI and 3 lags of every factor. HAC(h+1) errors.
beta[f,h] = change in India CPI y/y h months after factor f is 1 unit higher, others held fixed. Combined-scenario CIs use the joint covariance at each h."""
import pickle, warnings, numpy as np, pandas as pd, statsmodels.api as sm, sys, os
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from src_india_core import INCPI
m=pd.read_pickle(WORKDIR + 'monthly_base.pkl'); P=lambda s: pd.Period(s,'M')
oecd=pd.Series({P(f'{y}-{i+1:02d}'):v for y,vs in INCPI.items() for i,v in enumerate(vs)}).reindex(m.index); m['cpi_oecd']=(oecd/oecd.shift(12)-1)*100
FAC={'oil':'brent_yoy','inr':'usdinr_yoy','gfood':'global_food_yoy','repo':'repo_d12','fed':'fed_d12'}
H=24
SPECS={'main':('in_cpi','2002-01','2026-11'),'oecd':('cpi_oecd','2002-01','2025-03'),'post14':('in_cpi','2014-01','2026-11')}
OUT={}
for s,(tgt,a,b) in SPECS.items():
    y=m[tgt]; res={}
    for h in range(H+1):
        D=pd.DataFrame({'dy':y.shift(-h)-y.shift(1),'y1':y.shift(1),'y2':y.shift(2)})
        for k,c in FAC.items():
            D[k]=m[c]
            for L in range(1,4): D[f'{k}_L{L}']=m[c].shift(L)
        D=D.loc[a:b].dropna(); r=sm.OLS(D.dy,sm.add_constant(D.drop(columns='dy'))).fit(cov_type='HAC',cov_kwds={'maxlags':h+1})
        res[h]=(r.params[list(FAC)],r.cov_params().loc[list(FAC),list(FAC)],len(D))
    OUT[s]=res
pickle.dump(OUT,open(WORKDIR + 'lp_base.pkl','wb'))
for s in OUT:
    print(s)
    for k in FAC:
        b=[OUT[s][h][0][k] for h in range(H+1)]; se=[np.sqrt(OUT[s][h][1].loc[k,k]) for h in range(H+1)]
        print(' ',k,'h0-11 avg',round(np.mean(b[:12]),3),' h6',round(b[6],3),'±',round(1.96*se[6],3),' h12',round(b[12],3),'±',round(1.96*se[12],3),' h18',round(b[18],3),'±',round(1.96*se[18],3),' h24',round(b[24],3),'±',round(1.96*se[24],3),' n',OUT[s][12][2])
