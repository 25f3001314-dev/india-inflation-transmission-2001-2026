"""Stage 1: G01 India CPI history (with source segments, target band) and A01 data availability timeline."""
import os, sys, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *
O=OUTDIR + 'graphs/'
m=pd.read_pickle(WORKDIR + 'monthly.pkl'); fl=pd.read_pickle(WORKDIR + 'flags.pkl'); q=pd.read_pickle(WORKDIR + 'quarterly.pkl'); a=pd.read_pickle(WORKDIR + 'annual.pkl')
y=m.in_cpi; t=y.index.to_timestamp()
fig=plt.figure(figsize=(W,H)); header(fig,'India CPI inflation, 2000–2026','% year-on-year, monthly | shaded bands show which official series is used in each period')
ax=fig.add_axes([0.06,0.25,0.9,0.57])
src=fl.in_cpi_source; seg=(src!=src.shift()).cumsum()
lab={'OECD MEI CPI (CPI-IW based)':'① CPI-IW based (OECD)','RBI Handbook T238 CPI-Combined':'② CPI-C base 2012 (RBI)','RBI Handbook T162 CPI-C index, y/y computed':'③ CPI-C index (RBI)','MOSPI release (2025 base 2012; 2026 new base 2024)':'④ MOSPI (2026 base 2024)'}
shade=['#f4f4f4','#ffffff','#f4f4f4','#ffffff']
for i,(k,g) in enumerate(src.groupby(seg)):
    t0,t1=g.index.min().to_timestamp(),(g.index.max()+1).to_timestamp(); ax.axvspan(t0,t1,color=shade[i%4],lw=0)
    ax.text((t0+pd.Timedelta(days=40)) if i<3 else t1,16.9-1.0*i,lab.get(g.iloc[0],g.iloc[0]),ha='left' if i<3 else 'right',fontsize=9,color='#555')
tb=pd.Timestamp('2016-08-01'); ax.fill_between([tb,t[-1]],2,6,color=BLUE,alpha=.08,lw=0); ax.plot([tb,t[-1]],[4,4],color=BLUE,lw=1,ls='--')
ax.text(pd.Timestamp('2020-09-01'),2.25,'Target 4% ± 2 (since Aug 2016)',ha='left',fontsize=9,color=BLUE)
ax.plot(t,y.values,color=NAVY,lw=1.8); ax.set_ylabel('% y/y'); ax.set_ylim(-1,17.5)
for d,txt,off in [('2010-01','Food & fuel shock',(60,-8)),('2013-11','Rupee crisis',(0,22)),('2020-10','Covid supply shock',(-70,45)),('2022-04','Oil & food shock',(30,40))]:
    p=pd.Period(d,'M'); ax.annotate(txt,(p.to_timestamp(),y[p]),xytext=off,textcoords='offset points',ha='left',fontsize=9,color='#333',arrowprops=dict(arrowstyle='-',color='#999',lw=.8))
mx=y.idxmax(); footer(fig,f'Inflation peaked at {y.max():.1f}% in {mx}; since 2016 it has mostly stayed inside the 2–6% band. The series changes definition in 2018 and 2026, so long-run comparisons need care.',
  'Source: OECD MEI CPI (CPI-IW based) 2000–2017; RBI Handbook CPI-Combined 2018–2025; MOSPI releases 2025–2026 (base 2024 from 2026). Event labels are descriptive.')
save(fig,O+'G01_india_cpi_history')
# A01 availability
items=[('India CPI (headline)',m.in_cpi,'M'),('Brent crude',m.brent,'M'),('Global food index',m.global_food_idx,'M'),('USD/INR',m.usdinr,'M'),('RBI repo rate',m.repo,'M'),('US Fed funds rate',m.fedfunds,'M'),
       ('Domestic food inflation',m.in_food_cpi,'M'),('FPI equity flows',m.fpi_eq,'M'),('FPI debt flows',None,'NA'),('Current account balance',q.cad_pct_gdp,'Q'),('Bank credit',q.credit_bn,'Q'),
       ('Fuel excise (points only)',None,'P'),('Retail fuel prices',None,'NA'),('Monsoon rainfall',a.monsoon_pct_lpa,'A'),('Freight cost (proxy)',m.freight_idx,'M'),('M3 money supply',m.m3_yoy,'M'),
       ('Dollar index',m.dxy_broad,'M'),('Forex reserves',m.reserves_usd_mn,'M'),('Real GDP',q.rgdp,'Q'),('Import prices',None,'NA'),('Employment',None,'NA')]
fig=plt.figure(figsize=(W,H)); header(fig,'Data availability','Which months each variable covers (gaps are left empty, never filled) | 2000–2026')
ax=fig.add_axes([0.24,0.24,0.72,0.6]); n=len(items)
CL={'M':NAVY,'Q':BLUE,'A':ORANGE,'P':ORANGE}
for i,(nm,s,f) in enumerate(items):
    yy=n-1-i
    if s is None:
        if f=='P':
            for d in ['2014-05','2020-05','2021-11','2022-05']: ax.scatter(pd.Period(d,'M').to_timestamp(),yy,color=ORANGE,s=25,zorder=3)
        else: ax.text(pd.Timestamp('2000-03-01'),yy,'Not Available',va='center',fontsize=9,color=RED)
        continue
    s=s.dropna()
    if f=='A': idx=[pd.Timestamp(f'{int(k)}-06-01') for k in s.index]; ax.scatter(idx,[yy]*len(idx),color=ORANGE,s=14,marker='s')
    else:
        per=s.index; full=pd.period_range(per.min(),per.max(),freq=per.freq); have=pd.Series(1,index=per).reindex(full)
        run=(have.notna()!=have.notna().shift()).cumsum()
        for _,g in have.groupby(run):
            if g.notna().all(): ax.barh(yy,(g.index.max()+1).to_timestamp()-g.index.min().to_timestamp(),left=g.index.min().to_timestamp(),height=.55,color=CL[f])
ax.set_yticks(range(n),[it[0] for it in items][::-1],fontsize=10); ax.set_xlim(pd.Timestamp('2000-01-01'),pd.Timestamp('2027-01-01'))
for f,lb in [('M','Monthly'),('Q','Quarterly'),('A','Annual / irregular points')]: ax.barh(-5,1,color=CL[f],label=lb)
ax.set_ylim(-.7,n-.3); ax.legend(frameon=False,fontsize=9,loc='lower right',bbox_to_anchor=(1,1.0),ncol=3)
footer(fig,'Four series are Not Available (FPI debt, retail fuel prices, import prices, employment) and domestic food inflation exists only from 2014, so later models must use shorter samples or proxies.',
  'Source: audit/data_inventory.csv. Monthly, quarterly and annual data are analysed at their own frequency; nothing is interpolated.')
save(fig,O+'A01_data_availability')
