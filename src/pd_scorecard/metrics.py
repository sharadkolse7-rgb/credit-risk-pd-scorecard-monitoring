import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def ks_stat(y, pd_score):
    y=np.asarray(y); s=np.asarray(pd_score); order=np.argsort(-s); y=y[order]
    bad=np.cumsum(y)/max(y.sum(),1); good=np.cumsum(1-y)/max((1-y).sum(),1)
    return float(np.max(np.abs(bad-good)))
def discrimination(y,p):
    auc=float(roc_auc_score(y,p)); return {"auc":round(auc,4),"gini":round(2*auc-1,4),"ks":round(ks_stat(y,p),4)}
def calibration_table(y,p,bins=10):
    d=pd.DataFrame({"y":y,"p":p}); d["band"]=pd.qcut(d.p,bins,duplicates="drop")
    return d.groupby("band",observed=True).agg(n=("y","size"),mean_pd=("p","mean"),bad_rate=("y","mean")).reset_index().assign(band=lambda x:x.band.astype(str))
def decile_table(y,p):
    d=pd.DataFrame({"y":np.asarray(y),"p":np.asarray(p)}).sort_values("p",ascending=False).reset_index(drop=True)
    d["decile"]=pd.qcut(d.index,10,labels=range(1,11))
    out=d.groupby("decile",observed=True).agg(n=("y","size"),bads=("y","sum"),bad_rate=("y","mean"),mean_pd=("p","mean")).reset_index()
    out["bad_capture_pct"]=(out.bads.cumsum()/max(out.bads.sum(),1)*100).round(2); return out
def cutoff_table(y,p,cutoffs=(0.03,0.05,0.08,0.10,0.15,0.20,0.30)):
    y=np.asarray(y); p=np.asarray(p); rows=[]
    for c in cutoffs:
        accept=p<=c; rows.append({"pd_cutoff":c,"approval_rate":round(float(accept.mean()),4),"accepted_bad_rate":round(float(y[accept].mean()) if accept.any() else 0,4),"bad_capture_rejected_pct":round(float(y[~accept].sum()/max(y.sum(),1)*100),2)})
    return pd.DataFrame(rows)
def psi(expected, actual, bins=10):
    e=np.asarray(expected,dtype=float); a=np.asarray(actual,dtype=float)
    edges=np.unique(np.quantile(e,np.linspace(0,1,bins+1))); edges[0]=-np.inf; edges[-1]=np.inf
    ep=np.histogram(e,edges)[0]/len(e); ap=np.histogram(a,edges)[0]/len(a)
    ep=np.clip(ep,1e-4,None); ap=np.clip(ap,1e-4,None)
    return float(np.sum((ap-ep)*np.log(ap/ep)))
