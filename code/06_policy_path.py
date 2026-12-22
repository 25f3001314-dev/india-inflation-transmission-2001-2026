"""Final-slide chart: actual India CPI (2023-01..2026-11) + simulated paths for 24 months from 2026-12.
Baseline = AR(2) projection (illustrative). Scenario A = oil +10% (LP main-spec betas, 95% CI) + domestic food +5% (CPI-weight arithmetic, 12 months); rupee part not estimable.
Policy mix = govt halves the food shock + absorbs 50% of oil shock (ASSUMPTIONS). Optional repo +0.5 pp (LP beta, Weak)."""
import pickle, numpy as np, pandas as pd, statsmodels.api as sm, sys, os
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from config import ROOT, WORKDIR, OUTDIR
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
OUT=OUTDIR + ''
m=pd.read_pickle(WORKDIR + 'monthly.pkl'); LP=pickle.load(open(WORKDIR + 'lp_base.pkl','rb'))['main']
y=m.in_cpi.dropna(); last=y.index[-1]; H=24
fit=y.loc['2014-01':]; X=pd.DataFrame({'y1':fit.shift(1),'y2':fit.shift(2)}).dropna(); r=sm.OLS(fit.loc[X.index],sm.add_constant(X)).fit()
c,a1,a2=r.params['const'],r.params['y1'],r.params['y2']; path=[y.iloc[-2],y.iloc[-1]]
for h in range(H): path.append(c+a1*path[-1]+a2*path[-2])
base=np.array(path[2:]); idx=pd.period_range(last+1,periods=H,freq='M')
W=0.4586; food=np.array([W*5 if h<12 else 0 for h in range(H)])
oil=np.array([LP[h][0]['oil']*10 for h in range(H)]); oil_se=np.array([np.sqrt(LP[h][1].loc['oil','oil'])*10 for h in range(H)])
def jse(v,h):
    C=LP[h][1].loc[['oil','repo'],['oil','repo']].values; v=np.array(v); return float(np.sqrt(v@C@v))
repo=np.array([LP[h][0]['repo']*0.5 for h in range(H)])
shock=base+food+oil; pol=base+0.5*food+0.5*oil; pol_r=pol+repo
se_shock=oil_se; se_pol=0.5*oil_se; se_polr=np.array([jse([5,0.5],h) for h in range(H)])
D=pd.DataFrame({'month':idx.astype(str),'baseline_AR':base,'scenarioA_no_policy':shock,'scenarioA_no_policy_lo':shock-1.96*se_shock,'scenarioA_no_policy_hi':shock+1.96*se_shock,
  'policy_mix':pol,'policy_mix_lo':pol-1.96*se_pol,'policy_mix_hi':pol+1.96*se_pol,'policy_mix_plus_repo':pol_r,'policy_mix_plus_repo_lo':pol_r-1.96*se_polr,'policy_mix_plus_repo_hi':pol_r+1.96*se_polr})
os.makedirs(OUT+'stats',exist_ok=True); D.to_csv(OUT+'stats/policy_path_simulation.csv',index=False)
act=y.loc['2023-01':]
# ---- chart ----
fam='Carlito' if any('Carlito' in f.name for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':fam,'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9a9a9a'})
NAVY='#1F3A5F'; TEAL='#0B6573'; ORANGE='#E8742A'; GREY='#8a8a8a'; GREEN='#2E9E6B'
fig,ax=plt.subplots(figsize=(8.5,4.75)); fig.subplots_adjust(left=0.085,right=0.98,top=0.95,bottom=0.09)
ta=act.index.to_timestamp(); tf=idx.to_timestamp(); t0=pd.concat([act.tail(1)]).index.to_timestamp()
ax.axvspan(tf[0],tf[-1]+pd.Timedelta(days=31),color='#F3F6F9',lw=0)
ax.text(ta[len(ta)//2],10.75,'ACTUAL (official CPI)',ha='center',fontsize=10.5,color='#555',fontweight='bold')
ax.text(tf[len(tf)//2],10.75,'SIMULATED (model + assumptions)',ha='center',fontsize=10.5,color='#555',fontweight='bold')
ax.fill_between([pd.Timestamp('2023-01-01'),tf[-1]+pd.Timedelta(days=31)],2,6,color='#2563A8',alpha=.06,lw=0); ax.text(pd.Timestamp('2023-02-01'),2.15,'RBI target band 2–6%',fontsize=10.5,color='#2563A8')
ax.plot(ta,act.values,color=NAVY,lw=2.6,label='Actual CPI')
j=lambda arr: np.r_[act.iloc[-1],arr]; tj=np.r_[ta[-1:],tf]
ax.plot(tj,j(base),color=GREY,lw=1.8,ls='--',label='Baseline: AR projection')
ax.fill_between(tf,shock-1.96*se_shock,shock+1.96*se_shock,color=ORANGE,alpha=.15,lw=0); ax.plot(tj,j(shock),color=ORANGE,lw=2.4,label='Scenario A, no policy')
ax.fill_between(tf,pol-1.96*se_pol,pol+1.96*se_pol,color=GREEN,alpha=.18,lw=0); ax.plot(tj,j(pol),color=GREEN,lw=2.6,label='Scenario A + policy mix (food + excise)')
ax.plot(tj,j(pol_r),color=TEAL,lw=1.8,ls=':',label='Policy mix + repo 0.5 pp (Weak)')
ax.set_ylim(0,11.2); ax.set_xlim(pd.Timestamp('2022-12-01'),tf[-1]+pd.Timedelta(days=40)); ax.set_ylabel('CPI inflation, % y/y'); ax.grid(axis='y',color='#e5e5e5',lw=.8); ax.set_axisbelow(True)
ax.legend(loc='upper left',bbox_to_anchor=(0.0,0.93),frameon=False,fontsize=10,ncol=2)
# numbered milestones (burnup style)
pk=act.idxmax(); ms=[(ta[list(act.index).index(pk)],act.max(),'01',NAVY),(ta[-1],act.iloc[-1],'02',NAVY),(tf[5],shock[5],'03',ORANGE),(tf[11],pol[11],'04',GREEN),(tf[23],pol[23],'05',GREEN)]
for x,yv,n,cl in ms:
    ax.scatter([x],[yv],s=430,color=cl,zorder=5,edgecolor='white',linewidth=2); ax.text(x,yv,n,color='white',ha='center',va='center',fontsize=9.5,fontweight='bold',zorder=6)
fig.savefig(OUT+'graphs/P01_policy_path_actual_vs_simulated.png',dpi=300); fig.savefig(OUT+'graphs/P01_policy_path_actual_vs_simulated.svg'); plt.close(fig)
print('AR',round(c,3),round(a1,3),round(a2,3),'last',last,round(y.iloc[-1],2),'peak',pk,round(act.max(),2))
for h in [2,5,11,17,23]: print(h+1,idx[h],'base',round(base[h],2),'shock',round(shock[h],2),'±',round(1.96*se_shock[h],2),'pol',round(pol[h],2),'±',round(1.96*se_pol[h],2),'polr',round(pol_r[h],2),'±',round(1.96*se_polr[h],2),'relief',round(shock[h]-pol[h],2))
