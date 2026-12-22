"""WOE/IV transformation for an interpretable logistic scorecard."""
from __future__ import annotations
import numpy as np, pandas as pd
NUMERIC_FEATURES=["monthly_income","employment_tenure_months","bureau_tenure_months","utilisation","enquiries_6m","dpd_30_12m","dpd_90_24m","loan_amount","loan_tenure_months","debt_burden_ratio","income_stability"]
CATEGORICAL_FEATURES=["segment"]
FEATURES=NUMERIC_FEATURES+CATEGORICAL_FEATURES

class WOETransformer:
    def __init__(self, max_bins=8):
        self.max_bins=max_bins; self.bins={}; self.maps={}; self.iv={}
    def fit(self, X: pd.DataFrame, y):
        y=np.asarray(y).astype(int)
        for col in NUMERIC_FEATURES:
            edges=np.unique(np.quantile(X[col].astype(float), np.linspace(0,1,self.max_bins+1)))
            edges[0]=-np.inf; edges[-1]=np.inf; self.bins[col]=edges
            codes=np.digitize(X[col].astype(float), edges[1:-1], right=True)
            self.maps[col]=self._woe_map(codes,y); self.iv[col]=self._iv(codes,y,self.maps[col])
        for col in CATEGORICAL_FEATURES:
            codes=X[col].astype(str).values
            self.maps[col]=self._woe_map(codes,y); self.iv[col]=self._iv(codes,y,self.maps[col])
        return self
    @staticmethod
    def _woe_map(codes,y):
        out={}
        total_bad=max(y.sum(),1); total_good=max((1-y).sum(),1)
        for c in np.unique(codes):
            m=codes==c; bad=y[m].sum()+0.5; good=(1-y[m]).sum()+0.5
            out[c]=float(np.log((good/total_good)/(bad/total_bad)))  # positive WOE = lower risk
        return out
    @staticmethod
    def _iv(codes,y,mapping):
        total_bad=max(y.sum(),1); total_good=max((1-y).sum(),1); iv=0.0
        for c,woe in mapping.items():
            m=codes==c; iv += (((1-y[m]).sum()/total_good)-(y[m].sum()/total_bad))*woe
        return float(iv)
    def transform(self,X):
        out=pd.DataFrame(index=X.index)
        for col in NUMERIC_FEATURES:
            codes=np.digitize(X[col].astype(float), self.bins[col][1:-1], right=True)
            out[col]=pd.Series(codes,index=X.index).map(self.maps[col]).fillna(0.0)
        for col in CATEGORICAL_FEATURES:
            out[col]=X[col].astype(str).map(self.maps[col]).fillna(0.0)
        return out[FEATURES].astype(float)
    def fit_transform(self,X,y): return self.fit(X,y).transform(X)
