"""Stage 1: data audit. Builds the monthly, quarterly and annual panels without interpolation, checks duplicates/missing/CPI consistency.
Run after 01_build_monthly.py ( -> build/work/monthly_base.pkl, flags.pkl)."""
import re, os, glob, pickle, numpy as np, pandas as pd, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import src_extra as X, src_new as V, src_india_core as D2
O=OUTDIR + ''; os.makedirs(O+'audit',exist_ok=True)
m=pd.read_pickle(WORKDIR + 'monthly_base.pkl'); fl=pd.read_pickle(WORKDIR + 'flags.pkl'); P=lambda s: pd.Period(s,'M')
# ---------- 1. duplicate keys in raw transcriptions ----------
dup=[]
for f in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__))+'/src_*.py')):
    src=open(f).read()
    for mm in re.finditer(r'^([A-Z][A-Z0-9_]*)\s*=\s*(?:_p|_q)?\(?\s*"""(.*?)"""',src,re.S|re.M):
        keys=re.findall(r'(\d{4}-\d{2}(?:-\d{2})?)=',mm.group(2)); s=pd.Series(keys)
        dup.append({'file':os.path.basename(f),'series':mm.group(1),'n_keys':len(keys),'duplicate_dates':int(s.duplicated().sum()),
                    'dup_list':';'.join(s[s.duplicated()].unique()[:10])})
    for mm in re.finditer(r'^([A-Z][A-Z0-9_]*)\s*=\s*\{(.*?)\}\s*$',src,re.S|re.M):
        keys=re.findall(r"['\"]?(\d{4}(?:-\d{2})?)['\"]?\s*:",mm.group(2)); s=pd.Series(keys)
        if len(keys): dup.append({'file':os.path.basename(f),'series':mm.group(1),'n_keys':len(keys),'duplicate_dates':int(s.duplicated().sum()),'dup_list':';'.join(s[s.duplicated()].unique()[:10])})
DUP=pd.DataFrame(dup); DUP.to_csv(O+'audit/duplicate_check.csv',index=False)
# ---------- 2. new monthly / quarterly / annual frames ----------
fr=pd.Series({P(k):v for k,v in V.FREIGHT.items()}).reindex(m.index)
m['freight_idx']=fr; m['freight_yoy']=(fr/fr.shift(12)-1)*100
m['brent_inr_per_litre']=m['brent']*m['usdinr']/158.987   # crude cost in Rs per litre (1 bbl = 158.987 l)
m.to_pickle(WORKDIR + 'monthly.pkl')
qi=lambda d: pd.Series({pd.Period(k[:7],'Q'):v for k,v in d.items()})
q=pd.DataFrame({'cad_pct_gdp':qi(V.CAD),'rgdp':qi(V.RGDP),'credit_bn':qi(V.CREDIT)}).sort_index()
q['rgdp_yoy']=(q.rgdp/q.rgdp.shift(4)-1)*100; q['credit_yoy']=(q.credit_bn/q.credit_bn.shift(4)-1)*100
mq=m[['in_cpi','in_food_cpi','usdinr','usdinr_yoy','reserves_usd_mn','repo','fedfunds','brent_yoy']].copy(); mq.index=mq.index.asfreq('Q')
qa=mq.groupby(level=0).agg(lambda s: s.mean() if s.notna().sum()==3 else np.nan)   # quarter average only if all 3 months present
q=q.join(qa,how='left'); q.to_pickle(WORKDIR + 'quarterly.pkl')
ya=m[['in_cpi','in_food_cpi']].copy(); ya.index=ya.index.year
a=ya.groupby(level=0).agg(lambda s: s.mean() if s.notna().sum()==12 else np.nan)
a['monsoon_pct_lpa']=pd.Series(X.MONSOON_PCT_LPA); a.to_pickle(WORKDIR + 'annual.pkl')
# ---------- 3. inventory ----------
def span(s):
    s=s.dropna(); 
    if not len(s): return (None,None,0,0)
    full=s.index.min(); last=s.index.max()
    rng=pd.period_range(full,last,freq=s.index.freq) if hasattr(s.index,'freq') and s.index.freq else None
    miss=(len(rng)-len(s)) if rng is not None else np.nan
    return (str(full),str(last),len(s),miss)
INV=[]
def add(var,desc,unit,freq,src,s,status,note):
    f,l,n,miss=span(s); INV.append({'variable':var,'description':desc,'unit':unit,'frequency':freq,'source':src,'first':f,'last':l,'n_obs':n,'internal_gaps':miss,'status':status,'notes':note})
add('in_cpi','India headline CPI inflation','% y/y','Monthly','2001-2018 OECD MEI (CPI-IW based); 2019-2024 RBI Handbook CPI-C (base 2012); 2025 MOSPI (base 2012); 2026 MOSPI (base 2024)',m.in_cpi,'Available (spliced)','Series changes definition twice: see cpi_consistency.csv')
add('brent','Brent crude','USD/bbl','Monthly','FRED / EIA (transcribed)',m.brent,'Available','')
add('global_food_idx','World food price index','index','Monthly','FRED / IMF PFOODINDEXM',m.global_food_idx,'Available','Global proxy; not FAO index')
add('usdinr','USD/INR','INR per USD','Monthly','FRED EXINUS',m.usdinr,'Available','')
add('repo','RBI repo rate','%','Monthly (end-month from change dates)','RBI / freefincal + Business Standard',m.repo,'Available','2000 auction rates excluded; Dec-2025 5.25 inferred (v2 note)')
add('fedfunds','US effective fed funds','%','Monthly','FRED FEDFUNDS',m.fedfunds,'Available','')
add('in_food_cpi','India food inflation (CFPI / food & bev)','% y/y','Monthly','RBI Handbook T238/T162; OECD CPI-C food index; MOSPI',m.in_food_cpi,'Partial (2014+)','Before 2014 Not Available')
add('fpi_eq','FPI net equity flows','INR crore','Monthly','RBI Handbook (NSDL)',m.fpi_eq,'Partial (2019-04 to 2025-06)','Before 2019-04 and after 2025-06 Not Available')
add('fpi_debt','FPI net debt flows','INR crore','Monthly','—',pd.Series(dtype=float),'Not Available','NSDL/SEBI pages gave no numbers through this environment')
add('cad_pct_gdp','Current account balance (negative = deficit)','% of GDP','Quarterly','FRED INDB6BLTT02STSAQ (OECD)',q.cad_pct_gdp,'Available to 2024-Q4','2025-26 Not Available')
add('credit_bn','Bank credit to private non-fin. sector','INR bn','Quarterly','FRED CRDQINBPABIS (BIS)',q.credit_bn,'Available','Quarterly only; monthly bank credit Not Available')
add('excise_petrol','Central excise on petrol/diesel','INR/litre','Irregular (change points)','Business Standard/PTI 1-Aug-2022; Scroll 21-May-2022',pd.Series(dtype=float),'Partial (documented points only)','Monthly series Not Available; no interpolation')
add('retail_fuel_price','Retail petrol/diesel price','INR/litre','—','—',pd.Series(dtype=float),'Not Available','')
add('monsoon_pct_lpa','SW monsoon rainfall','% of LPA','Annual','IMD (transcribed)',a.monsoon_pct_lpa,'Available except 2023','2023 Not Available; must not be repeated monthly')
add('freight_idx','US PPI deep-sea freight (shipping cost proxy)','index Jun1988=100','Monthly','FRED PCU483111483111P',fr,'Available','US producer price proxy, not India-specific freight')
add('m3','Broad money M3','INR bn','Monthly','FRED MYAGM3INM189N (IMF IFS)',m.m3_yoy,'Partial (to 2018-12)','2019+ Not Available (series discontinued)')
add('import_prices','India import price / unit value index','index','—','—',pd.Series(dtype=float),'Not Available','')
add('employment','Unemployment / employment','%','—','—',pd.Series(dtype=float),'Not Available','Needed for stage 8; PLFS not fetched')
add('rgdp','Real GDP','INR mn','Quarterly','FRED NGDPRNSAXDCINQ (IMF)',q.rgdp,'Available','')
add('dxy_broad','US dollar broad index','index','Monthly','FRED DTWEXBGS',m.dxy_broad,'Partial (2006+)','')
add('reserves_usd_mn','Forex reserves','USD mn','Monthly','FRED TRESEGINM052N',m.reserves_usd_mn,'Available to 2026-09','')
add('ip','Industrial production index','index','Monthly','FRED (OECD)',m.ip_yoy,'Partial (to 2023-01)','')
INV=pd.DataFrame(INV); INV.to_csv(O+'audit/data_inventory.csv',index=False)
# ---------- 4. CPI consistency ----------
oecd=pd.Series({P(f'{y}-{i+1:02d}'):v for y,vs in D2.INCPI.items() for i,v in enumerate(vs)}).sort_index(); oecd_y=((oecd/oecd.shift(12)-1)*100).dropna()
rbi_y=pd.Series({P(k):v for k,v in X.IN_HEAD_YOY_RBI.items()})
rows=[]
for nm,s in [('RBI CPI-C y/y (Handbook)',rbi_y)]:
    j=pd.concat([oecd_y,s],axis=1,keys=['oecd','other']).dropna()
    rows.append({'comparison':f'OECD MEI CPI y/y vs {nm}','overlap':f'{j.index.min()}..{j.index.max()}','n':len(j),'pearson_r':round(j.oecd.corr(j.other),3),
                 'mean_diff_pp':round((j.oecd-j.other).mean(),2),'max_abs_diff_pp':round((j.oecd-j.other).abs().max(),2)})
src=fl['in_cpi_source']; seg=src.groupby((src!=src.shift()).cumsum()).agg(['first','size'])
for _,r in seg.iterrows():
    idx=src[src==r['first']].index; rows.append({'comparison':'segment in in_cpi','overlap':f'{idx.min()}..{idx.max()}','n':int(r['size']),'pearson_r':np.nan,'mean_diff_pp':np.nan,'max_abs_diff_pp':np.nan,'note':r['first']})
CPC=pd.DataFrame(rows); CPC.to_csv(O+'audit/cpi_consistency.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
print(DUP[DUP.duplicate_dates>0].to_string() if (DUP.duplicate_dates>0).any() else 'no duplicate dates in raw series'); print(len(DUP),'series checked')
print(INV[['variable','frequency','first','last','n_obs','internal_gaps','status']].to_string())
print(CPC.to_string())

# Cleaned panels as CSV (the same data the pickles hold), for readers who do not run Python
for _nm, _df in [('monthly', m), ('quarterly', q), ('annual', a)]:
    _df.to_csv(os.path.join(ROOT, 'data', 'clean', f'india_{_nm}_panel.csv'), float_format='%.6g')
