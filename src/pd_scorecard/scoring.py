from pathlib import Path
import joblib, pandas as pd
from .data_generation import generate_applications, split_by_time
from .features import FEATURES
from .model import ScorecardModel
ROOT=Path(__file__).resolve().parents[2]
# Policy bands, inclusive at both edges. Both values are on the cutoff
# grid evaluated in metrics.cutoff_table / the pipeline policy table, so
# the approval vs bad-rate trade-off at the operating point is measured,
# not interpolated. Pinned by tests/test_cutoff_policy.py.
APPROVE_MAX_PD=0.08
MANUAL_REVIEW_MAX_PD=0.15
_cache=None
def decision_band(pd_value: float) -> str:
    if pd_value<=APPROVE_MAX_PD: return "approve"
    if pd_value<=MANUAL_REVIEW_MAX_PD: return "manual_review"
    return "decline"
def load_model():
    global _cache
    if _cache is not None: return _cache
    p=ROOT/"artifacts"/"model_bundle.joblib"
    if p.exists(): _cache=joblib.load(p)["champion"]
    else:
        df=generate_applications(n=25000,seed=7); train,_,_=split_by_time(df); tr=train[train.approved==1]
        _cache=ScorecardModel().fit(tr[FEATURES],tr.default_12m.astype(int))
    return _cache
def score_applicant(payload: dict):
    model=load_model(); row=pd.DataFrame([payload]); pd_value=float(model.predict_pd(row[FEATURES])[0]); score=int(model.predict_score(row[FEATURES])[0])
    decision=decision_band(pd_value)
    return {"pd":round(pd_value,4),"score":score,"decision":decision,"reason_codes":model.reason_codes(row.iloc[0])}
