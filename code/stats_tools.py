"""Shared statistics: effective-n correlation p-value, LP lag profile with HAC CI, BH correction."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
def acf(x,k): x=x-x.mean(); return np.array([np.sum(x[j:]*x[:-j])/np.sum(x*x) for j in range(1,k+1)])
def corr_eff(x,y):
    d=pd.concat([x,y],axis=1).dropna(); n=len(d)
    if n<8: return dict(n=n,r=np.nan,rho=np.nan,p_naive=np.nan,n_eff=np.nan,p_eff=np.nan)
    a,b=d.iloc[:,0].values,d.iloc[:,1].values; r=np.corrcoef(a,b)[0,1]; rho=stats.spearmanr(a,b)[0]
    J=max(1,n//5); neff=n/(1+2*np.sum(acf(a,J)*acf(b,J))); neff=float(np.clip(neff,3,n))
    t=lambda nn: r*np.sqrt((nn-2)/(1-r**2)); p=2*stats.t.sf(abs(t(n)),n-2); pe=2*stats.t.sf(abs(t(neff)),max(neff-2,1))
    return dict(n=n,r=r,rho=rho,p_naive=p,n_eff=neff,p_eff=pe)
def lp_profile(y,x,H,ylags=2,xlags=3):
    """beta_h: change in y from t-1 to t+h per 1 unit of x at t, controlling ylags of y and xlags of x. HAC(h+1)."""
    out=[]
    for h in range(H+1):
        D=pd.DataFrame({'dy':y.shift(-h)-y.shift(1),'x':x})
        for L in range(1,ylags+1): D[f'y{L}']=y.shift(L)
        for L in range(1,xlags+1): D[f'x{L}']=x.shift(L)
        D=D.dropna()
        if len(D)<20: out.append((h,np.nan,np.nan,np.nan,len(D))); continue
        r=sm.OLS(D.dy,sm.add_constant(D.drop(columns='dy'))).fit(cov_type='HAC',cov_kwds={'maxlags':h+1})
        out.append((h,r.params['x'],r.bse['x'],r.pvalues['x'],len(D)))
    P=pd.DataFrame(out,columns=['h','beta','se','p','n']); P['lo']=P.beta-1.96*P.se; P['hi']=P.beta+1.96*P.se
    ok=P.p.notna(); P['q_bh']=np.nan
    if ok.sum(): P.loc[ok,'q_bh']=multipletests(P.loc[ok,'p'],method='fdr_bh')[1]
    return P
def reliability(P,expected):
    """Reliable: >=3 horizons BH q<0.05 with expected sign. Weak: 1-2 BH-significant or >=3 raw p<0.05. Unsupported: none, or significant with wrong sign."""
    sig=P[P.q_bh<0.05]; raw=P[P.p<0.05]
    if len(sig):
        dom=np.sign(sig.beta.sum())
        if expected and dom!=expected: return 'Unsupported / Incorrect','significant but opposite to economic theory (likely confounding)'
        return ('Reliable','') if len(sig)>=3 else ('Weak / Uncertain','only 1-2 horizons survive BH correction')
    if len(raw)>=3: return 'Weak / Uncertain','significant only before multiple-testing correction'
    return 'Unsupported / Incorrect','no horizon significant'
