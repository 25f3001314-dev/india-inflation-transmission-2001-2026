"""Build the cleaned monthly + annual dataset. No interpolation except where flagged (US CPI Oct-2025 missing in source -> left missing)."""
import sys, os, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from src_fred_core import FEDFUNDS, USCPI, BRENT
from src_india_core import EXINUS, INCPI, INCPI_YOY_MOSPI, REPO_CHANGES
import src_extra as X
OUT=os.path.join(ROOT,'data','clean')
P=lambda s: pd.Period(s,'M')
def ser(d): return pd.Series({P(k):v for k,v in d.items()})
def parse(s): return ser({t.split('=')[0]:(np.nan if t.split('=')[1]=='nan' else float(t.split('=')[1])) for t in s.split()})
def byyear(d): return ser({f'{y}-{i+1:02d}':v for y,vals in d.items() for i,v in enumerate(vals)})
idx=pd.period_range('1999-01','2026-11',freq='M')
m=pd.DataFrame(index=idx); flag=pd.DataFrame(index=idx)
yoy=lambda s: (s/s.shift(12)-1)*100
m['fedfunds']=parse(FEDFUNDS)
us=parse(USCPI).reindex(idx); m['us_cpi_yoy']=yoy(us)   # Oct-2025 missing in source -> Oct-2025 and Oct-2026 y/y missing
m['brent']=parse(BRENT); m['brent_yoy']=yoy(m.brent.reindex(idx))
m['usdinr']=byyear(EXINUS); m['usdinr_yoy']=yoy(m.usdinr)
# repo month-end from change list (2000 auction cut-offs excluded)
ch=[(pd.Timestamp(t.split('=')[0]),float(t.split('=')[1])) for t in REPO_CHANGES.split()]
ch=[c for c in ch if c[0]>=pd.Timestamp('2000-06-01')]
days=pd.date_range('2000-06-01','2026-11-30',freq='D'); rs=pd.Series(np.nan,index=days)
for d,v in ch: rs[d]=v
rme=rs.ffill().resample('ME').last(); rme.index=rme.index.to_period('M'); m['repo']=rme
# India headline CPI y/y with source flag
oecd=byyear(INCPI).reindex(idx); h=yoy(oecd); hflag=pd.Series(np.where(h.notna(),'OECD MEI CPI (CPI-IW based)',''),index=idx)
for k,v in X.IN_HEAD_YOY_RBI.items(): h[P(k)]=v; hflag[P(k)]='RBI Handbook T238 CPI-Combined'
hi=ser(X.IN_HEAD_IDX_RBI).reindex(idx); hy=yoy(hi)
for p_,v in hy.dropna().items():
    if p_>=P('2023-08'): h[p_]=round(v,2); hflag[p_]='RBI Handbook T162 CPI-C index, y/y computed'
for k,v in X.__dict__.get('_dummy',{}).items(): pass
for k,v in INCPI_YOY_MOSPI.items():
    if P(k)>=P('2025-08'): h[P(k)]=v; hflag[P(k)]='MOSPI release (2025 base 2012; 2026 new base 2024)'
m['in_cpi']=h; flag['in_cpi_source']=hflag
# India food CPI y/y
f=pd.Series(np.nan,index=idx); ff=pd.Series('',index=idx)
fo=yoy(ser(X.IN_FOOD_IDX_OECD).reindex(idx))
for p_,v in fo.dropna().items():
    if p_<P('2017-04'): f[p_]=round(v,2); ff[p_]='OECD/FRED CPI-C food & bev index, y/y computed'
for k,v in X.IN_FOOD_YOY_RBI.items(): f[P(k)]=v; ff[P(k)]='RBI Handbook T238'
fr=yoy(ser(X.IN_FOOD_IDX_RBI).reindex(idx))
for p_,v in fr.dropna().items():
    if p_>=P('2023-08'): f[p_]=round(v,2); ff[p_]='RBI Handbook T162 index, y/y computed'
for k,v in {'2026-10':8.94,'2026-11':9.04}.items(): f[P(k)]=v; ff[P(k)]='MOSPI Nov-2026 release (CFPI, base 2024)'
m['in_food_cpi']=f; flag['in_food_source']=ff
# ESTIMATE: CPI excluding food & beverages, derived from RBI CPI-C indices with 2012 weight 45.86% (not official core; still contains fuel)
w=0.4586; H=ser(X.IN_HEAD_IDX_RBI).reindex(idx); F=ser(X.IN_FOOD_IDX_RBI).reindex(idx)
exf=(H-w*F)/(1-w); m['in_exfood_cpi_EST']=yoy(exf).round(2)
# FPI, reserves, trade, global food, M3, IP, DXY
m['fpi_eq']=ser(X.FPI_EQ); m['fpi_eq_12m']=m.fpi_eq.rolling(12).sum()
m['reserves_usd_mn']=ser(X.RESERVES); m['reserves_yoy']=yoy(m.reserves_usd_mn); m['reserves_chg_usd_bn']=m.reserves_usd_mn.diff()/1000
m['exports_bn']=ser(X.EXPORTS_BN); m['imports_bn']=ser(X.IMPORTS_BN); m['trade_bal_bn']=m.exports_bn-m.imports_bn
m['trade_bal_3m']=m.trade_bal_bn.rolling(3).mean()
m['global_food_idx']=ser(X.GLOBAL_FOOD); m['global_food_yoy']=yoy(m.global_food_idx)
m['m3_yoy']=yoy(ser(X.M3_BN).reindex(idx)); m['ip_yoy']=yoy(ser(X.IND_IP).reindex(idx))
m['dxy_broad']=ser(X.DXY_BROAD); m['dxy_yoy']=yoy(m.dxy_broad)
# import-price proxies in rupees
m['brent_inr_yoy']=yoy(m.brent*m.usdinr); m['food_inr_yoy']=yoy(m.global_food_idx*m.usdinr)
m['fed_d12']=m.fedfunds.diff(12); m['repo_d12']=m.repo.diff(12)
m['monsoon_pct_lpa_annual']=[X.MONSOON_PCT_LPA.get(p_.year,np.nan) for p_ in idx]
m=m.loc['2000-01':]; flag=flag.loc['2000-01':]
out=m.join(flag); out.index=out.index.astype(str); out.index.name='month'
out.to_csv(os.path.join(OUT,'india_macro_monthly_clean.csv'),float_format='%.4f')
m.to_pickle(WORKDIR + 'monthly_base.pkl'); flag.to_pickle(WORKDIR + 'flags.pkl')
print(m.notna().sum().to_string()); print(m.loc['2026-06':,['in_cpi','in_food_cpi','fpi_eq','reserves_usd_mn','trade_bal_bn','global_food_idx']])
