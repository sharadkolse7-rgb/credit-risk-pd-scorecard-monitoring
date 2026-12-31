import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def ks_stat(y, pd_score):
    y=np.asarray(y); s=np.asarray(pd_score); order=np.argsort(-s); y=y[order]
    bad=np.cumsum(y)/max(y.sum(),1); good=np.cumsum(1-y)/max((1-y).sum(),1)
    return float(np.max(np.abs(bad-good)))
def discrimination(y,p):
    auc=float(roc_auc_score(y,p)); return {"auc":round(auc,4),"gini":round(2*auc-1,4),"ks":round(ks_stat(y,p),4)}
def _validate_binary(y,p):
    """Shared input checks for calibration: equal length, non-empty,
    binary outcomes, probabilities in [0, 1]. Raises ValueError otherwise,
    so a silent NaN or a percentage passed as a probability cannot produce
    a plausible-looking calibration table."""
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    if y.shape!=p.shape or y.ndim!=1:
        raise ValueError("y and p must be one-dimensional and the same length")
    if len(y)==0:
        raise ValueError("y and p must not be empty")
    if not np.all(np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError("predicted PDs must be finite probabilities in [0, 1]")
    if not set(np.unique(y)).issubset({0.0,1.0}):
        raise ValueError("outcomes y must be binary 0/1")
    return y,p
def wilson_interval(successes,n,z=1.959964):
    """Wilson score interval for a binomial proportion (default 95%).

    Chosen over the Wald (normal) interval, which collapses to a point at
    0 or n successes and can go below 0 in low-bad-rate bands, and over
    Clopper-Pearson, which is exact but conservative (wider than needed
    for a monitoring chart). See docs/calibration.md."""
    if n<=0 or not 0<=successes<=n:
        raise ValueError("need 0 <= successes <= n and n > 0")
    phat=successes/n; denom=1+z*z/n
    centre=(phat+z*z/(2*n))/denom
    half=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/denom
    return float(max(0.0,centre-half)),float(min(1.0,centre+half))
def calibration_table(y,p,bins=10):
    """Equal-frequency (quantile) calibration bands with uncertainty.

    The first four columns (band, n, mean_pd, bad_rate) are unchanged from
    the original table so the dashboard and committed CSV keep working.
    Added columns make noise distinguishable from miscalibration:
    expected vs observed bads, observed/expected ratio, signed error, and
    a 95% Wilson interval for the observed bad rate. If mean_pd lies
    inside the interval, the gap is consistent with binomial noise at
    this band size; outside it, the band deserves investigation (with
    10 bands, roughly one interval in twenty misses by chance alone)."""
    y,p=_validate_binary(y,p)
    if not isinstance(bins,int) or bins<1:
        raise ValueError("bins must be a positive integer")
    d=pd.DataFrame({"y":y,"p":p}); d["band"]=pd.qcut(d.p,bins,duplicates="drop")
    out=d.groupby("band",observed=True).agg(n=("y","size"),mean_pd=("p","mean"),bad_rate=("y","mean"),observed_bads=("y","sum")).reset_index()
    out["band"]=out.band.astype(str)
    out["observed_bads"]=out.observed_bads.astype(int)
    out["expected_bads"]=out.n*out.mean_pd
    # Expected bads of exactly 0 only happens if every PD in the band is 0;
    # the ratio is then undefined, reported as NaN rather than inf.
    out["oe_ratio"]=np.where(out.expected_bads>0,out.observed_bads/out.expected_bads,np.nan)
    out["calibration_error"]=out.bad_rate-out.mean_pd
    ci=[wilson_interval(o,n) for o,n in zip(out.observed_bads,out.n)]
    out["bad_rate_ci_low"]=[c[0] for c in ci]; out["bad_rate_ci_high"]=[c[1] for c in ci]
    out["mean_pd_in_ci"]=(out.mean_pd>=out.bad_rate_ci_low)&(out.mean_pd<=out.bad_rate_ci_high)
    return out[["band","n","mean_pd","bad_rate","observed_bads","expected_bads","oe_ratio","calibration_error","bad_rate_ci_low","bad_rate_ci_high","mean_pd_in_ci"]]
def calibration_summary(y,p,bins=10):
    """Headline calibration numbers for the same quantile bands.

    ece: expected calibration error, the n-weighted mean absolute gap
    between mean PD and observed bad rate across bands (in probability
    units; 0.01 = 1 percentage point). mce: the worst single band.
    oe_ratio: overall observed/expected bads (calibration-in-the-large;
    1.0 is perfect on average even if individual bands are off).
    brier: mean squared error of the PD itself; it mixes discrimination
    with calibration, so it is reported for completeness, not as a pure
    calibration verdict. A Hosmer-Lemeshow p-value is deliberately not
    reported: it is binning-dependent and, at portfolio sample sizes,
    rejects for gaps too small to matter commercially."""
    y,p=_validate_binary(y,p); table=calibration_table(y,p,bins=bins)
    return {"n":int(len(y)),"bands":int(len(table)),
            "mean_pd":round(float(p.mean()),4),"bad_rate":round(float(y.mean()),4),
            "expected_bads":round(float(p.sum()),1),"observed_bads":int(y.sum()),
            "oe_ratio":round(float(y.sum()/p.sum()),4) if p.sum()>0 else None,
            "ece":round(float((table.n/len(y)*table.calibration_error.abs()).sum()),4),
            "mce":round(float(table.calibration_error.abs().max()),4),
            "brier":round(float(np.mean((p-y)**2)),4),
            "bands_mean_pd_outside_ci":int((~table.mean_pd_in_ci).sum())}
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
