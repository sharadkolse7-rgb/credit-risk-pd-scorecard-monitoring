import pandas as pd
from .metrics import psi
from .features import NUMERIC_FEATURES

def feature_psi(train,oot):
    return pd.DataFrame([{"feature":c,"psi":round(psi(train[c],oot[c]),4)} for c in NUMERIC_FEATURES]).sort_values("psi",ascending=False)
def vintage_table(df):
    booked=df[df.approved==1].copy()
    return booked.groupby("application_month").agg(booked=("application_id","size"),bad_rate=("default_12m","mean"),mean_true_pd=("true_pd","mean")).reset_index()
def roll_rate_table(df):
    booked=df[df.approved==1]
    out=pd.crosstab(booked.dpd_bucket_6m,booked.dpd_bucket_12m,normalize="index").round(4).reset_index()
    return out
