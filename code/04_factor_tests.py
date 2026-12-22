"""Stage 1 graphs: CPI history, data availability, one graph per factor (trend, CPI comparison, r, beta, 95% CI, lag 0-24, BH, source, sample)."""
import os, sys, pickle, numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from style import *; from stats_tools import corr_eff, lp_profile, reliability
import src_new as V
import matplotlib.dates as mdates, textwrap
from scipy import stats
O=OUTDIR + 'graphs/'; os.makedirs(O,exist_ok=True)
m=pd.read_pickle(WORKDIR + 'monthly.pkl'); q=pd.read_pickle(WORKDIR + 'quarterly.pkl'); a=pd.read_pickle(WORKDIR + 'annual.pkl'); fl=pd.read_pickle(WORKDIR + 'flags.pkl')
ts=lambda s: s.index.to_timestamp()
y=m.in_cpi
ROWS=[]
def factor_chart(fid,name,x,yv,trend,trend_lab,freq,H,unit,expected,source,caveat,lagunit='months',step=1):
    P=lp_profile(yv,x,H); c=corr_eff(x,yv)
    rel,why=reliability(P,expected)
    sig=P[P.q_bh<0.05]
    if len(sig): pk=sig.loc[sig.beta.abs().idxmax()]
    else: pk=P.loc[P.beta.abs().idxmax()]
    d=pd.concat([x,yv],axis=1).dropna(); per=f'{d.index.min()} to {d.index.max()}'
    fig=plt.figure(figsize=(W,H_)); header(fig,f'{name} and India CPI inflation',f'{trend_lab}  |  sample {per}  |  frequency: {freq}')
    gs=fig.add_gridspec(2,3,left=0.06,right=0.98,top=0.82,bottom=0.25,width_ratios=[1.25,1.25,0.85],hspace=0.35,wspace=0.28)
    a1=fig.add_subplot(gs[0,0]); tr=trend.loc[trend.first_valid_index():trend.last_valid_index()]; a1.plot(ts(tr),tr.values,color=NAVY,lw=1.4); a1.set_title(trend_lab.split('|')[0].strip(),loc='left',fontsize=11)
    a2=fig.add_subplot(gs[1,0],sharex=a1); yy=yv.loc[trend.dropna().index.min():] if freq!='Annual' else yv
    yy=yy.loc[yy.first_valid_index():yy.last_valid_index()]; a2.plot(ts(yy),yy.values,color=GRAY,lw=1.4); a2.set_title('India CPI inflation (% y/y)',loc='left',fontsize=11); a2.axhline(0,color=LIGHT,lw=.8)
    a3=fig.add_subplot(gs[:,1]); hh=P.h*step
    a3.fill_between(hh,P.lo,P.hi,color=BLUE,alpha=.15,lw=0); a3.plot(hh,P.beta,color=BLUE,lw=2)
    s=P.q_bh<0.05; a3.scatter(hh[s],P.beta[s],color=NAVY,s=28,zorder=3,label='Significant after BH (q<0.05)')
    a3.scatter(hh[~s],P.beta[~s],facecolor='white',edgecolor=BLUE,s=18,zorder=3,label='Not significant')
    a3.axhline(0,color='#555',lw=.8); a3.set_xlabel(f'Months after the change in the factor' if lagunit=='months' else 'Months after (quarterly data)'); a3.set_ylabel('Change in CPI inflation (pp)')
    a3.set_title(f'Lag profile, per {unit} (95% CI)',loc='left',fontsize=11); a3.legend(frameon=False,fontsize=9,loc='best')
    a4=fig.add_subplot(gs[:,2]); a4.axis('off')
    sgn='Positive (raises CPI)' if pk.beta>0 else 'Negative (lowers CPI)'
    lines=[('Pearson r (same period)',f'{c["r"]:.2f}'),('Spearman ρ',f'{c["rho"]:.2f}'),('p (autocorr.-adjusted)',f'{c["p_eff"]:.3f}  (n_eff {c["n_eff"]:.0f} of {c["n"]})'),
           ('Peak lag',f'{int(pk.h*step)} month'+('' if int(pk.h*step)==1 else 's')),('Regression β at peak',f'{pk.beta:+.3f} pp'),('95% CI',f'{pk.lo:+.3f} to {pk.hi:+.3f}'),
           ('Significance (BH q)',f'{pk.q_bh:.3f}'),('Significant lags',f'{len(sig)} of {len(P)}'),('Direction',sgn if len(sig) else 'No reliable direction'),('Classification',rel)]
    yy0=0.98
    for k,v in lines:
        a4.text(0,yy0,k,fontsize=9.5,color='#666',transform=a4.transAxes,va='top'); a4.text(0,yy0-0.045,v,fontsize=11,color=('#b00' if k=='Classification' and rel.startswith('Unsup') else '#111'),fontweight='bold' if k in('Classification','Regression β at peak') else 'normal',transform=a4.transAxes,va='top'); yy0-=0.1
    tk=(f'{"" if unit.startswith("₹") else "1 "}{unit} → CPI {pk.beta:+.3f} pp at {int(pk.h*step)} month{'' if int(pk.h*step)==1 else 's'} (95% CI {pk.lo:+.3f} to {pk.hi:+.3f}); {rel}' + (f' – {why}' if why else '') + f'. {caveat}')
    footer(fig,tk,f'Source: {source}. CPI: OECD MEI (CPI-IW based) to 2017, RBI CPI-C 2018-2025, MOSPI base-2024 in 2026. β from local projections: CPI(t+h)−CPI(t−1) on factor(t), controls 2 CPI lags + 3 factor lags, HAC SE. Association, not causation.')
    save(fig,O+fid)
    P.insert(0,'factor',fid); P['freq']=freq
    ROWS.append(dict(factor=fid,name=name,freq=freq,sample=per,n=c['n'],pearson_r=c['r'],spearman=c['rho'],p_naive=c['p_naive'],n_eff=c['n_eff'],p_eff=c['p_eff'],
        peak_lag_months=int(pk.h*step),beta_peak=pk.beta,ci_lo=pk.lo,ci_hi=pk.hi,q_bh_peak=pk.q_bh,n_sig_lags=len(sig),direction=sgn if len(sig) else 'none',classification=rel,reason=why,unit=unit,source=source))
    return P
H_=H
PROF=[]
PROF.append(factor_chart('F01_brent','Brent crude oil',m.brent_yoy,y,m.brent,'Brent crude (USD/bbl) | model uses % y/y','Monthly',24,'pp higher Brent y/y growth',+1,'FRED/EIA Brent','Oil reaches CPI with a long lag via fuel, transport and inputs.'))
PROF.append(factor_chart('F02_global_food','Global food prices',m.global_food_yoy,y,m.global_food_idx,'World food price index | model uses % y/y','Monthly',24,'pp higher global food y/y growth',+1,'FRED/IMF PFOODINDEXM','Global index is only a proxy; India trades little food.'))
PROF.append(factor_chart('F03_usdinr','USD/INR exchange rate',m.usdinr_yoy,y,m.usdinr,'USD/INR (rupees per dollar) | model uses % y/y (up = weaker rupee)','Monthly',24,'pp faster rupee depreciation',+1,'FRED EXINUS','Bivariate result; rupee falls in global slowdowns, so confounding is likely.'))
PROF.append(factor_chart('F04_repo','RBI repo rate',m.repo_d12,y,m.repo,'RBI repo rate (%) | model uses 12-month change (pp)','Monthly',24,'pp higher repo (12-m change)',-1,'RBI policy announcements','RBI raises rates when inflation is high (reverse causality).'))
PROF.append(factor_chart('F05_fed','US Federal Funds rate',m.fed_d12,y,m.fedfunds,'Effective fed funds rate (%) | model uses 12-month change (pp)','Monthly',24,'pp higher Fed rate (12-m change)',None,'FRED FEDFUNDS','Fed effect on India passes through capital flows and the rupee.'))
PROF.append(factor_chart('F06_domestic_food','Domestic food inflation',m.in_food_cpi,y,m.in_food_cpi,'India food inflation (% y/y) | CFPI / food & beverages','Monthly',24,'pp higher food inflation',+1,'RBI Handbook T238/T162, OECD CPI-C food, MOSPI','Food is ~46% of CPI-C, so the same-month link is partly arithmetic.'))
PROF.append(factor_chart('F07_fpi_equity','FPI equity flows',m.fpi_eq/1000,y,m.fpi_eq/1000,"Net FPI equity flows (₹ '000 crore per month) | + = inflow",'Monthly',12,"₹1,000 crore more monthly inflow",None,'RBI Handbook (NSDL data)','Only 75 months (2019-2025); lags limited to 12 months.'))
PROF.append(factor_chart('F09_current_account','Current account balance',q.cad_pct_gdp,q.in_cpi,q.cad_pct_gdp,'Current account balance (% of GDP) | negative = deficit','Quarterly',8,'pp of GDP higher balance (smaller deficit)',-1,'FRED INDB6BLTT02STSAQ (OECD)','Quarterly data; lag shown in months (quarters × 3).',lagunit='quarters',step=3))
PROF.append(factor_chart('F10_bank_credit','Bank credit growth',q.credit_yoy,q.in_cpi,q.credit_yoy,'Bank credit to private non-financial sector (% y/y)','Quarterly',8,'pp faster credit growth',+1,'FRED CRDQINBPABIS (BIS)','Quarterly data; credit also responds to inflation (nominal effect).',lagunit='quarters',step=3))
PROF.append(factor_chart('F13_freight','Freight and shipping costs',m.freight_yoy,y,m.freight_idx,'US PPI deep-sea freight (Jun 1988=100) | model uses % y/y','Monthly',24,'pp higher freight-cost growth',+1,'FRED PCU483111483111P','US freight price index used as a proxy for global shipping costs.'))
PROF.append(factor_chart('F14_m3','M3 money supply',m.m3_yoy,y,m.m3_yoy,'Broad money M3 (% y/y)','Monthly',24,'pp faster M3 growth',+1,'FRED MYAGM3INM189N (IMF IFS)','M3 data end in Dec 2018; CPI in that period is the CPI-IW based series.'))
PR=pd.concat(PROF); SUM=pd.DataFrame(ROWS)
# ---------- Monsoon (annual) ----------
fig=plt.figure(figsize=(W,H_)); header(fig,'Monsoon rainfall and India inflation (annual data)','South-west monsoon (% of long-period average) vs CPI and food inflation | annual, 2001-2026 (2023 Not Available)')
gs=fig.add_gridspec(2,3,left=0.06,right=0.98,top=0.82,bottom=0.25,width_ratios=[1.25,1.25,0.85],hspace=0.35,wspace=0.28)
a1=fig.add_subplot(gs[0,0]); ms=a.monsoon_pct_lpa.dropna(); col=[RED if v<90 else NAVY for v in ms]
a1.bar(ms.index,ms.values,color=col,width=.7); a1.axhline(100,color=GRAY,lw=.8); a1.set_ylim(70,115); a1.set_title('Monsoon, % of LPA (red = deficient, <90%)',loc='left',fontsize=11)
a2=fig.add_subplot(gs[1,0],sharex=a1); a2.plot(a.index,a.in_cpi,color=GRAY,lw=1.6,marker='o',ms=3,label='CPI'); a2.plot(a.index,a.in_food_cpi,color=ORANGE,lw=1.6,marker='o',ms=3,label='Food CPI')
a2.set_title('Annual average inflation (% y/y)',loc='left',fontsize=11); a2.legend(frameon=False,fontsize=9)
a3=fig.add_subplot(gs[:,1]); MR=[]
for lag,lab,clr,tgt in [(0,'same year','#aaa','in_cpi'),(1,'next year',NAVY,'in_cpi'),(1,'next year (food, 2014+)',ORANGE,'in_food_cpi')]:
    d=pd.DataFrame({'x':a.monsoon_pct_lpa,'y':a[tgt].shift(-lag)}).dropna()
    r=stats.linregress(d.x,d.y); tcrit=stats.t.ppf(.975,len(d)-2)
    MR.append(dict(target=tgt,lag_years=lag,n=len(d),pearson_r=r.rvalue,spearman=stats.spearmanr(d.x,d.y)[0],slope=r.slope,ci_lo=r.slope-tcrit*r.stderr,ci_hi=r.slope+tcrit*r.stderr,p=r.pvalue))
    if lag==1: a3.scatter(d.x,d.y,color=clr,s=30,label=f'{lab}: r={r.rvalue:.2f}, p={r.pvalue:.2f}, n={len(d)}'); xx=np.linspace(d.x.min(),d.x.max(),10); a3.plot(xx,r.intercept+r.slope*xx,color=clr,lw=1.2)
a3.set_xlabel('Monsoon rainfall in year t (% of LPA)'); a3.set_ylabel('Inflation in year t+1 (%)'); a3.legend(frameon=False,fontsize=9); a3.set_title('Monsoon this year vs inflation next year',loc='left',fontsize=11)
MR=pd.DataFrame(MR); a4=fig.add_subplot(gs[:,2]); a4.axis('off'); yy0=.98
for _,r in MR.iterrows():
    lab=('CPI' if r.target=='in_cpi' else 'Food CPI')+(' same year' if r.lag_years==0 else ' next year')
    for k,v in [(lab,''),('  r / Spearman',f'{r.pearson_r:.2f} / {r.spearman:.2f}'),('  slope per 1 pp LPA',f'{r.slope:+.3f} pp'),('  95% CI',f'{r.ci_lo:+.3f} to {r.ci_hi:+.3f}'),('  p, n',f'{r.p:.3f}, {r.n}')]:
        a4.text(0,yy0,k+('  '+v if v else ''),fontsize=9.5,color='#111' if not k.startswith('  ') else '#333',fontweight='bold' if not k.startswith('  ') else 'normal',transform=a4.transAxes,va='top'); yy0-=0.052
    yy0-=0.025
mrel='Weak / Uncertain' if (MR.p<0.05).any() else 'Unsupported / Incorrect'
a4.text(0,yy0,'Classification',fontsize=9.5,color='#666',transform=a4.transAxes,va='top'); a4.text(0,yy0-.045,mrel+' (n ≤ 24)',fontsize=11,fontweight='bold',transform=a4.transAxes,va='top')
nx=MR.iloc[1]; footer(fig,f'A 10 pp weaker monsoon goes with {(-10*nx.slope):+.2f} pp CPI inflation next year (95% CI {(-10*nx.ci_hi):+.2f} to {(-10*nx.ci_lo):+.2f}); with ≤24 annual points this is {mrel.lower()}. Monthly rainfall Not Available.',
       'Source: IMD seasonal rainfall (% of LPA) as transcribed from IMD; CPI annual average of monthly y/y (only years with all 12 months). Annual data are never repeated as monthly values. Association, not causation.')
save(fig,O+'F12_monsoon'); MR.to_csv(O+'../stats/monsoon_annual.csv',index=False) if os.path.isdir(O+'../stats') else None
SUM=pd.concat([SUM,pd.DataFrame([dict(factor='F12_monsoon',name='Monsoon rainfall',freq='Annual',sample=f'{int(a.monsoon_pct_lpa.dropna().index.min())}-{int(a.monsoon_pct_lpa.dropna().index.max())}',n=int(nx.n),pearson_r=nx.pearson_r,spearman=nx.spearman,peak_lag_months=12,beta_peak=nx.slope,ci_lo=nx.ci_lo,ci_hi=nx.ci_hi,q_bh_peak=nx.p,classification=mrel,unit='pp of LPA',source='IMD')])])
# ---------- Fuel taxes (documented points only) ----------
fig=plt.figure(figsize=(W,H_)); header(fig,'Fuel taxes vs crude oil cost','Central excise on petrol and diesel (₹/litre, documented points only) vs crude cost in ₹/litre | monthly crude, 2001-2026')
ax=fig.add_axes([0.06,0.25,0.6,0.57]); cr=m.brent_inr_per_litre.dropna(); ax.plot(ts(cr),cr,color=GRAY,lw=1.4,label='Crude cost (Brent × USD/INR ÷ 159 litres)')
pts=pd.DataFrame(V.EXCISE_POINTS,columns=['month','a','petrol','b','diesel','src']); pts['t']=pd.PeriodIndex(pts.month,freq='M').to_timestamp()
ax.scatter(pts.t,pts.petrol,color=NAVY,s=60,zorder=3,label='Excise on petrol (documented)'); ax.scatter(pts.t,pts.diesel,color=ORANGE,s=60,marker='s',zorder=3,label='Excise on diesel (documented)')
for _,r in pts.iterrows(): ax.annotate(f'₹{r.petrol:g}',(r.t,r.petrol),textcoords='offset points',xytext=(6,6),fontsize=9,color=NAVY)
ax.set_ylabel('₹ per litre'); ax.legend(frameon=False,fontsize=9,loc='upper left'); ax.set_title('Points are not joined: no monthly tax series is available',loc='left',fontsize=11)
c1,c2=cr.loc['2014-06'],cr.loc['2016-01']; d1,d2=cr.loc['2021-10'],cr.loc['2022-05']
a4=fig.add_axes([0.70,0.25,0.28,0.57]); a4.axis('off'); yy0=.98
for k,v in [('Nov-2014 to Jan-2016',f'+₹12.00 petrol, +₹13.77 diesel; crude cost fell ₹{c1-c2:.1f}/l'),('Mar–May 2020','+₹13 petrol, +₹16 diesel (oil crash)'),('Nov 2021','−₹5 petrol, −₹10 diesel'),('May 2022',f'−₹8 petrol, −₹6 diesel; FM: ≈ ₹1 lakh crore a year'),('Oct-2021 → May-2022',f'crude cost rose ₹{d2-d1:.1f}/l'),('Regression β / correlation','Not Available'),('Retail fuel price series','Not Available'),('Classification','Not testable (descriptive only)')]:
    a4.text(0,yy0,k,fontsize=9.5,color='#666',transform=a4.transAxes,va='top'); w=textwrap.fill(v,40); a4.text(0,yy0-0.045,w,fontsize=10.5,color='#111',transform=a4.transAxes,va='top',linespacing=1.3); yy0-=0.105+0.045*w.count(chr(10))
footer(fig,f'Government moved excise against crude: it kept ₹12–14/l of a ₹{c1-c2:.0f}/l fall in 2014–16 and gave back ₹13–16/l when crude cost rose ₹{d2-d1:.0f}/l in 2021–22. Effect on CPI cannot be estimated without a monthly tax/retail series.',
       'Source: Business Standard/PTI, 1 Aug 2022 (minister reply); Scroll, 21 May 2022 (FM statement); FRED Brent and EXINUS. Crude cost excludes refining, freight, dealer margin and state VAT.')
save(fig,O+'F11_fuel_taxes')
# ---------- FPI debt: Not Available ----------
fig=plt.figure(figsize=(W,H_)); header(fig,'FPI debt flows and India CPI inflation','Status: Not Available')
fig.text(0.06,0.70,'No monthly FPI debt-flow numbers could be retrieved for this study.',fontsize=16,color='#111')
fig.text(0.06,0.60,'• NSDL / SEBI pages did not return numbers in this environment (several attempts).\n• No value has been estimated, interpolated or copied from another series.\n• Needed to fill this graph: NSDL monthly "Debt" net investment (₹ crore), 2001–2026.',fontsize=13,color='#333',va='top',linespacing=1.8)
footer(fig,'FPI debt cannot be tested yet; any claim about it in this study is Unsupported until the data are added.','Source attempted: NSDL FPI Monitor, SEBI bulletin.')
save(fig,O+'F08_fpi_debt_NOT_AVAILABLE')
SUM=pd.concat([SUM,pd.DataFrame([dict(factor='F08_fpi_debt',name='FPI debt flows',classification='Not Available'),dict(factor='F11_fuel_taxes',name='Fuel taxes / retail fuel prices',classification='Not testable (descriptive only)')])])
os.makedirs(O+'../stats',exist_ok=True); MR.to_csv(O+'../stats/monsoon_annual.csv',index=False)
PR.to_csv(O+'../stats/lag_profiles.csv',index=False); SUM.to_csv(O+'../stats/factor_summary.csv',index=False)
pd.set_option('display.width',250)
print(SUM[['factor','n','pearson_r','p_eff','peak_lag_months','beta_peak','ci_lo','ci_hi','q_bh_peak','n_sig_lags','classification']].round(3).to_string())
