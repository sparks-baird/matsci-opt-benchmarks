"""Does the optional sum constraint create trade-offs? (Section 2.2, supplementary S-1.4)

For benchmark problems with n = 5, 10 (20 random subsets of the 20 numerical
hyperparameters each) and n = 20 (8 search seeds), the surrogate is compared with and
without x1 + ... + xn <= 1, at train_frac = 1, noise rank 0.5, other inputs at the CrabNet
defaults. Per case and per setting (box_, sum_):

- rho_rt, rho_size: Spearman correlation of MAE with runtime and model size, 4,000 points
- best, sumx: lowest MAE found and the sum of x there
- half_runtime, half_model_size: extra MAE (eV) when the output must be at most half its
  value at the lowest-MAE point (values above 0.5 mean that no such point was found)
- budget_needed: smallest sum of x within 0.011 eV (run-to-run noise) of the box optimum
- n_needed: inputs whose removal (x = 0) from the constrained optimum costs over 0.011 eV

Usage, from the repository root, with OMP_NUM_THREADS=1 and up to 8 workers in parallel:
    CRABNET_SURROGATE=surrogate_models_hgbr_mono.pkl python constraint_tradeoff.py WORKER
    python constraint_tradeoff.py collect   # writes constraint_tradeoff.csv
"""
import glob, json, os, sys
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
B={"N":(1,10),"alpha":(0,1),"d_model":(100,1024),"dim_feedforward":(1024,4096),"dropout":(0,1),"emb_scaler":(0,1),"epochs_step":(5,20),"eps":(1e-7,1e-4),"fudge":(0,.1),"heads":(1,10),"k":(2,10),"lr":(1e-4,6e-3),"pe_resolution":(2500,10000),"ple_resolution":(2500,10000),"pos_scaler":(0,1),"weight_decay":(0,1),"batch_size":(32,256),"out_hidden4":(32,512),"betas1":(.5,.9999),"betas2":(.5,.9999)}
D=dict(N=3,alpha=.5,d_model=512,dim_feedforward=2048,dropout=.1,emb_scaler=1/3,epochs_step=10,eps=1e-6,fudge=.02,heads=4,k=6,lr=1e-3,pe_resolution=5000,ple_resolution=5000,pos_scaler=1/3,weight_decay=0,batch_size=128,out_hidden4=128,betas1=.9,betas2=.999)
INT=[h for h in B if h in('N','d_model','dim_feedforward','epochs_step','heads','k','pe_resolution','ple_resolution','batch_size','out_hidden4')]
H=list(B); lo=np.array([B[h][0] for h in H],float); hi=np.array([B[h][1] for h in H],float); d0=np.array([D[h] for h in H],float)
TABLE = "data/processed/crabnet_hyperparameter/crabnet_hyperparameter_v2.parquet"
OUT = "reports/crabnet_hyperparameter_immi/figures/constraint_tradeoff"


def size_terms(N, dm, ff, ou):
    dm, ff, ou, N = dm / 1e3, ff / 1e3, ou / 1e3, np.asarray(N, float)
    return np.c_[np.ones_like(N), dm, dm**2, N, N*dm, N*dm**2, N*ff, N*dm*ff, ou, ou**2, ou*dm]


if len(sys.argv) > 1 and sys.argv[1] != "collect":
    _s = joblib.load(os.environ["CRABNET_SURROGATE"])
    M = {o: (_s[o], list(_s[o].feature_names_in_)) for o in ("mae", "runtime")} | {"model_size": None}
    # model size follows from the network dimensions: least squares on the exact terms
    _t = pd.read_parquet(TABLE, columns=["N", "d_model", "dim_feedforward", "out_hidden4", "elem_prop", "model_size"])
    _t = _t[_t.elem_prop == "mat2vec"]
    SZ = np.linalg.lstsq(size_terms(_t.N, _t.d_model.to_numpy(), _t.dim_feedforward.to_numpy(), _t.out_hidden4.to_numpy()), _t.model_size, rcond=None)[0]
i1,i2,ie,ip=(H.index(k) for k in('betas1','betas2','emb_scaler','pos_scaler'))
def full(x,idx):
    v=np.tile(d0,(len(x),1))
    if i2 in idx and i1 not in idx: v[:,i1]=.5  # keeps betas1 <= betas2 feasible
    v[:,idx]=lo[idx]+x*(hi-lo)[idx]; return v
def native(v): return (v[:,i1]<=v[:,i2]+1e-12)&(v[:,ie]+v[:,ip]<=1+1e-9)
def pred(v,o):
    if o=='model_size':
        return size_terms(*(np.round(v[:,H.index(h)]) for h in('N','d_model','dim_feedforward','out_hidden4')))@SZ
    m,c=M[o]; f=pd.DataFrame(v,columns=H); f[INT]=f[INT].round(); f['train_frac']=1.; f['bias']=0; f['use_RobustL1']=1; f['elem_prop_magpie']=0; f['elem_prop_mat2vec']=1; f['elem_prop_onehot']=0
    if o!='model_size': f[o+'_rank']=.5
    return m.predict(f[c])
def draw(n,N,mode,rng,idx):
    out=[];k=0
    while k<N:
        x=rng.random((4*N,n)) if mode=='box' else rng.dirichlet(np.ones(n+1),4*N)[:,:n]
        x=x[native(full(x,idx))]; out.append(x); k+=len(x)
    return np.vstack(out)[:N]
def proj(x,mode):
    x=np.clip(x,0,1)
    if mode=='sum': s=x.sum(1,keepdims=True); x=np.where(s>1,x/np.maximum(s,1),x)
    return x
def search(f,x0,mode,rng,idx,rounds=40,pop=60,kids=1500):
    x=x0; y=f(full(x,idx)); k=np.argsort(y)[:pop]; x,y=x[k],y[k]
    for r in range(rounds):
        p=x[rng.integers(0,len(x),kids)].copy(); q=x[rng.integers(0,len(x),kids)]
        sig=.3*.9**r; mask=rng.random(p.shape)<max(.15,2/p.shape[1]); c=p+mask*rng.normal(0,sig,p.shape)+(rng.random((kids,1))<.3)*.5*(q-p)
        z=rng.random(p.shape)<.05; c=np.where(z,0,c)
        # exchange budget between two inputs
        a=rng.integers(0,p.shape[1],kids); b=rng.integers(0,p.shape[1],kids); t=rng.random(kids)*c[np.arange(kids),a]*(rng.random(kids)<.5); c[np.arange(kids),a]-=t; c[np.arange(kids),b]+=t*(a!=b)
        c=proj(c,mode); c=c[native(full(c,idx))]; yc=f(full(c,idx)); x=np.vstack([x,c]); y=np.r_[y,yc]; k=np.argsort(y)[:pop]; x,y=x[k],y[k]
    return x[0],y[0]
def case(n,seed):
    rng=np.random.default_rng(1000*n+seed); idx=np.sort(rng.choice(20,n,replace=False)) if n<20 else np.arange(20)
    r=dict(n=n,seed=seed)
    for mode in('box','sum'):
        x=draw(n,4000,mode,rng,idx); v=full(x,idx); y={o:pred(v,o) for o in M}
        r[mode+'_rho_rt']=spearmanr(y['mae'],y['runtime'])[0]; r[mode+'_rho_size']=spearmanr(y['mae'],y['model_size'])[0] if y['model_size'].std()>1 else np.nan
        r[mode+'_median']=np.median(y['mae'])
        xb,yb=search(lambda v:pred(v,'mae'),x,mode,rng,idx); r[mode+'_best']=yb; r[mode+'_sumx']=xb.sum()
        vb=full(xb[None],idx)
        for o in('runtime','model_size'):
            t=pred(vb,o)[0]/2
            g=lambda v:pred(v,'mae')+10*np.maximum(0,np.log(pred(v,o)/t))
            r[f'{mode}_half_{o}']=search(g,x,mode,rng,idx,rounds=25)[1]-yb
        if mode=='sum':
            z=np.repeat(xb[None],n,0); z[np.arange(n),np.arange(n)]=0; ok=native(full(z,idx)); dl=pred(full(z,idx),'mae')-yb
            r['n_needed']=int(((dl>.011)&ok).sum()); r['n_active5']=int((xb>.05).sum()); r['top']=H[idx[xb.argmax()]]; r['top_share']=xb.max()
        else:
            best=yb; s0=x
    # smallest total that gets within 0.011 eV (typical run-to-run noise) of the unconstrained best
    g=lambda v:((v[:,idx]-lo[idx])/(hi-lo)[idx]).sum(1)+1000*np.maximum(0,pred(v,'mae')-best-.011)
    r['budget_needed']=search(g,s0,'box',rng,idx,rounds=60)[1]
    return r


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        rows = [json.load(open(f)) for f in glob.glob(f"{OUT}_*.json")]
        pd.DataFrame(rows).sort_values(["n", "seed"]).to_csv(f"{OUT}.csv", index=False)
    else:
        jobs = [(n, s) for n, c in ((5, 20), (10, 20), (20, 8)) for s in range(c)]
        for n, s in jobs[int(sys.argv[1])::8]:
            r = {k: (v if isinstance(v, (str, int)) else float(v)) for k, v in case(n, s).items()}
            json.dump(r, open(f"{OUT}_{n}_{s}.json", "w"))
