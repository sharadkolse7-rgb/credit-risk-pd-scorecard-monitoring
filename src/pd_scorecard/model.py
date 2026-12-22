"""Champion logistic scorecard and gradient-boosting challenger."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from .features import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, WOETransformer

class ScorecardModel:
    """WOE logistic regression scaled to points: 600 at 50:1 good:bad odds, PDO=50."""
    def __init__(self): self.woe=WOETransformer(); self.lr=LogisticRegression(max_iter=1000,C=1.0)
    def fit(self,X,y,sample_weight=None):
        Xw=self.woe.fit_transform(X,y); self.lr.fit(Xw,y,sample_weight=sample_weight); return self
    def predict_pd(self,X): return self.lr.predict_proba(self.woe.transform(X))[:,1]
    @staticmethod
    def pd_to_score(pd_values):
        p=np.clip(np.asarray(pd_values,dtype=float),1e-6,1-1e-6); odds_good=(1-p)/p
        return np.round(600 + 50/np.log(2)*np.log(odds_good/50)).astype(int)
    def predict_score(self,X): return self.pd_to_score(self.predict_pd(X))
    def reason_codes(self,row: pd.Series, top_n=4):
        xw=self.woe.transform(pd.DataFrame([row])) .iloc[0]
        contrib={f: float(self.lr.coef_[0][i]*xw[f]) for i,f in enumerate(FEATURES)}
        labels={"utilisation":"High revolving utilisation","enquiries_6m":"Many recent credit enquiries","dpd_30_12m":"Recent 30+ DPD history","dpd_90_24m":"Serious delinquency history","debt_burden_ratio":"High debt burden versus income","monthly_income":"Income level versus obligations","employment_tenure_months":"Short employment tenure","bureau_tenure_months":"Limited bureau history","income_stability":"Income stability","loan_amount":"Requested loan amount","loan_tenure_months":"Requested tenure","segment":"Segment risk profile"}
        worst=sorted(contrib.items(),key=lambda kv:kv[1],reverse=True)[:top_n]  # positive logit contribution raises PD
        return [{"feature":k,"reason":labels.get(k,k),"contribution":round(v,4)} for k,v in worst if v>0]

def make_challenger():
    pre=ColumnTransformer([("num",StandardScaler(),NUMERIC_FEATURES),("cat",OneHotEncoder(handle_unknown="ignore"),CATEGORICAL_FEATURES)])
    # HistGradientBoosting is used honestly as the challenger; it is not XGBoost.
    return make_pipeline(pre,HistGradientBoostingClassifier(max_iter=120,learning_rate=0.04,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=0.1,random_state=42))
