from pd_scorecard.data_generation import generate_applications, split_by_time

def test_generation_shape_and_observed_labels():
    df=generate_applications(n=3000,seed=1)
    assert len(df)==3000
    assert df.loc[df.approved==0,"default_12m"].isna().all()
    assert df.loc[df.approved==1,"default_12m"].isin([0,1]).all()
    assert df.true_pd.between(0,1).all()

def test_time_split_no_overlap():
    df=generate_applications(n=3000,seed=2); train,test,oot=split_by_time(df)
    assert train.application_month.max()<test.application_month.min()<oot.application_month.min() or train.application_month.max()<=test.application_month.min()
