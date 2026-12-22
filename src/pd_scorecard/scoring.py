from pathlib import Path
import joblib, pandas as pd
from .data_generation import generate_applications, split_by_time
from .features import FEATURES
from .model import ScorecardModel
ROOT=Path(__file__).resolve().parents[2]
_cache=None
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
    decision="approve" if pd_value<=0.08 else ("manual_review" if pd_value<=0.15 else "decline")
    return {"pd":round(pd_value,4),"score":score,"decision":decision,"reason_codes":model.reason_codes(row.iloc[0])}
