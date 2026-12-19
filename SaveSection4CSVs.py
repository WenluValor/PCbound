"""Run python SaveSection4CSVs.py with NumPy and SciPy installed.
Writes 36 CSV files under replicates/ next to this script, replacing matching files.
Each model uses the same simulated observations for a given n, c and replication.
The exposure and response cell counts are generated jointly for each fold.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.stats import norm

ROOT=Path(__file__).resolve().parent
R, F, SEED = 5000, 5, 20261216
NS=(1000,10000)
GRID=(-3,-2,-1,-.5,0,.5,1,2,3)
A,S,Y=np.indices((2,2,2)).reshape(3,-1)

def target(t):
    assert abs(t)<.30
    return (.2*(.30+t)+.8*max(t,0))/(.53+t)

def cell_prob(t):
    h=.35+.30*S+t*A
    p=.5*np.where(A==S,.6,.4)*np.where(Y==1,h,1-h)
    assert np.isclose(p.sum(),1) and np.isclose(p@(A*Y)*2,.53+t)
    return p

def estimate(counts,complete):
    """Vectorized score evaluation at each (replicate,fold,cell)."""
    n=counts[0].sum()
    train=counts.sum(axis=1,keepdims=True)-counts
    tr=train.reshape(len(train),F,2,2,2) # A,S,Y
    size=tr.sum(-1)
    if np.any(size==0): raise ValueError('Empty training cell')
    p=size/size.sum(-1,keepdims=True)
    if complete:
        # Labels 0,1 index S. Outcome regressions pool both arms.
        mu=tr[...,1].sum(2)/size.sum(2)
        g0,g1=p[:,:,0],p[:,:,1]
        w=S
    else:
        # Labels (S,A) = (0,1),(0,0),(1,1),(1,0). Stable sort
        # places policy 1 first at exact ties, as for a negative contrast.
        mu=(tr[...,1]/size)[:,:,::-1,:].swapaxes(-1,-2).reshape(len(train),F,4)
        g0=np.zeros_like(mu); g1=np.zeros_like(mu)
        g0[...,1::2]=p[:,:,0]; g1[...,::2]=p[:,:,1]
        w=2*S+1-A
        assert np.allclose(mu[...,w],tr[:,:,A,S,1]/size[:,:,A,S])
    idx=np.argsort(mu,axis=-1,kind='stable')
    inv=np.argsort(idx,axis=-1)
    def order(a): return np.take_along_axis(a,idx,axis=-1)
    def undo(a): return np.take_along_axis(a,inv,axis=-1)
    D=order(g0-g1).cumsum(-1)[...,:-1]
    gaps=np.diff(order(mu),axis=-1)
    pos=np.maximum(D,0)
    theta=(pos*gaps).sum(-1)
    eta=(mu*g1).sum(-1)
    alphas=np.cumsum(((D>0)*gaps)[...,::-1],axis=-1)[...,::-1]
    alpha=undo(np.pad(alphas,((0,0),(0,0),(0,1))))
    beta=undo(-np.diff(np.pad(pos,((0,0),(0,0),(1,1))),axis=-1))
    assert np.allclose(theta,(alpha*(g0-g1)).sum(-1))
    assert np.allclose(theta,(beta*mu).sum(-1))
    q=.5*(g0+g1)
    residual=(Y-mu[...,w])/q[...,w]
    by_arm=np.stack([(alpha*g0).sum(-1),(alpha*g1).sum(-1)],-1)
    B=theta[...,None]+beta[...,w]*residual+2*(1-2*A)*(alpha[...,w]-by_arm[...,A])
    M=eta[...,None]+g1[...,w]*residual+2*A*(mu[...,w]-eta[...,None])
    if not complete:
        assert np.allclose(M,eta[...,None]+2*A*(Y-eta[...,None]))
    def mean(score): return (counts*score).sum((1,2))/n
    num,den=mean(B),mean(M)
    est=np.divide(num,den,out=np.zeros_like(num),where=den>0)
    safe=np.where(den>0,den,1)[:,None,None]
    phi=np.where((den>0)[:,None,None],(B-est[:,None,None]*M)/safe,0)
    se=np.sqrt(mean(phi**2)/n)
    assert np.allclose(mean(phi),0) and np.all(np.isfinite(se))
    return est,se,den

def run():
    rng=np.random.default_rng(SEED)
    out=ROOT/'replicates'
    out.mkdir(exist_ok=True)
    z2,z1=norm.ppf(.975),norm.ppf(.95)
    for n in NS:
        assert n%F==0
        for c in GRID:
            t=c/np.sqrt(n)
            L=target(t)
            # Exactly one draw per setting. Both estimators see identical fold counts.
            counts=rng.multinomial(n//F,cell_prob(t),size=(R,F))
            for model in ['Complete','Partial']:
                est,se,den=estimate(counts,model=='Complete')
                assert np.all(den>0) and np.all(se>0)
                lo,hi=est-z2*se,est+z2*se
                lower=np.maximum(0,est-z1*se)
                scaled=np.sqrt(n)*(est-L)
                z=(est-L)/se
                path=out/f'{model}_n{n}_c{c:g}.csv'
                with path.open('w',newline='') as f:
                    w=csv.writer(f)
                    w.writerow('model n c t rep seed model_correct true_L eta_true estimate eta_hat se scaled_error studentized ci_low ci_high covered_2s lower_limit lower_covers_L'.split())
                    w.writerows((model,n,c,t,i+1,SEED,int(model=='Partial' or c==0),
                                 L,.53+t,est[i],den[i],se[i],scaled[i],z[i],lo[i],hi[i],
                                 int(lo[i]<=L<=hi[i]),lower[i],int(lower[i]<=L)) for i in range(R))
                print(path.name, R)
if __name__=='__main__': run()
