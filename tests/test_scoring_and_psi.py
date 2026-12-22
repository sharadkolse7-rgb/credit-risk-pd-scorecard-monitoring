import numpy as np
from pd_scorecard.data_generation import generate_applications, split_by_time
from pd_scorecard.features import FEATURES
from pd_scorecard.metrics import psi
from pd_scorecard.model import ScorecardModel

def test_scorecard_scores_and_reasons():
    df=generate_applications(n=12000,seed=3); train,_,_=split_by_time(df); tr=train[train.approved==1]
    model=ScorecardModel().fit(tr[FEATURES],tr.default_12m.astype(int))
    p=model.predict_pd(tr[FEATURES].head(20)); s=model.predict_score(tr[FEATURES].head(20))
    assert np.all((p>0)&(p<1)); assert len(s)==20
    assert isinstance(model.reason_codes(tr.iloc[0]),list)

def test_psi_identical_is_small_and_shift_is_larger():
    rng=np.random.default_rng(0); x=rng.normal(0,1,5000)
    assert psi(x,x)<0.01
    assert psi(x,x+1.0)>0.25
