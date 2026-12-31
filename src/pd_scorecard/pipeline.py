"""End-to-end training, reject inference, monitoring and artifact generation."""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from .data_generation import generate_applications, split_by_time
from .features import FEATURES
from .metrics import calibration_summary, calibration_table, decile_table, discrimination, psi
from .model import ScorecardModel, make_challenger
from .monitoring import feature_psi, roll_rate_table, vintage_table

ROOT=Path(__file__).resolve().parents[2]

def reject_inference_augmentation(model, train):
    """Parceling/augmentation: rejected applicants enter twice with fractional
    weights equal to model PD (bad) and 1-PD (good), scaled by 0.5. This does
    not create true labels; it only reduces approval-selection bias."""
    approved=train[train.approved==1].copy(); rejected=train[train.approved==0].copy()
    p=model.predict_pd(rejected)
    bad=rejected.copy(); bad["default_12m"]=1; bad["sample_weight"]=0.5*p
    good=rejected.copy(); good["default_12m"]=0; good["sample_weight"]=0.5*(1-p)
    approved["sample_weight"]=1.0
    return pd.concat([approved,bad,good],ignore_index=True)

def run_pipeline(n=60000, seed=42, root: Path = ROOT):
    df=generate_applications(n=n,seed=seed); train,test,oot=split_by_time(df)
    tr=train[train.approved==1]; te=test[test.approved==1]; oo=oot[oot.approved==1]
    champion=ScorecardModel().fit(tr[FEATURES],tr.default_12m.astype(int))
    challenger=make_challenger().fit(tr[FEATURES],tr.default_12m.astype(int))
    # Reject inference retrain
    aug=reject_inference_augmentation(champion,train)
    champion_ri=ScorecardModel().fit(aug[FEATURES],aug.default_12m.astype(int),sample_weight=aug.sample_weight)
    results={}; preds={}
    for name,frame in [("train",tr),("test",te),("oot",oo)]:
        y=frame.default_12m.astype(int)
        for label,p in [("champion",champion.predict_pd(frame[FEATURES])),("challenger_hist_gradient_boosting",challenger.predict_proba(frame[FEATURES])[:,1]),("champion_reject_inference",champion_ri.predict_pd(frame[FEATURES]))]:
            results.setdefault(label,{})[name]={**discrimination(y,p),"n":int(len(frame)),"bad_rate":round(float(y.mean()),4),"mean_pd":round(float(np.mean(p)),4)}
            preds[(label,name)]=p
    # Policy table uses all OOT applicants for approval rate, booked bad rate where observed.
    oot_all_pd=champion.predict_pd(oot[FEATURES]); oot_booked_pd=champion.predict_pd(oo[FEATURES])
    policy=[]
    for c in [0.03,0.05,0.08,0.10,0.15,0.20,0.30]:
        accept_all=oot_all_pd<=c; accept_booked=oot_booked_pd<=c
        policy.append({"pd_cutoff":c,"approval_rate_all_applicants":round(float(accept_all.mean()),4),"accepted_booked_bad_rate":round(float(oo.default_12m.values[accept_booked].mean()) if accept_booked.any() else 0,4)})
    fairness=oot.assign(pd=oot_all_pd,score=champion.predict_score(oot[FEATURES]),accept=lambda d:d.pd<=0.10).groupby("segment").agg(applicants=("application_id","size"),approval_rate_at_10pct_pd=("accept","mean"),mean_pd=("pd","mean"),mean_score=("score","mean"),observed_bad_rate_booked=("default_12m","mean")).reset_index()
    perm=permutation_importance(challenger,te[FEATURES],te.default_12m.astype(int),n_repeats=5,random_state=42,scoring="roc_auc")
    importance=pd.DataFrame({"feature":FEATURES,"permutation_auc_drop":perm.importances_mean}).sort_values("permutation_auc_drop",ascending=False)
    summary={
      "data":"Synthetic only; no real customer/bureau/AECB/SIMAH data",
      "rows":int(len(df)),"approval_rate_legacy":round(float(df.approved.mean()),4),
      "splits":{k:int(len(v)) for k,v in [("train",train),("test",test),("oot",oot)]},
      "booked_bad_rate":{k:round(float(v.default_12m.mean()),4) for k,v in [("train",tr),("test",te),("oot",oo)]},
      "metrics":results,
      "score_psi_train_vs_oot":round(psi(champion.predict_pd(tr[FEATURES]),champion.predict_pd(oo[FEATURES])),4),
      "calibration_oot":calibration_summary(oo.default_12m.astype(int),preds[("champion","oot")]),
      "iv":{k:round(v,4) for k,v in sorted(champion.woe.iv.items(),key=lambda kv:-kv[1])},
      "reject_inference":"Parceling/augmentation with fractional weights; compare champion vs champion_reject_inference. OOT booked metrics remain selection-biased.",
      "challenger_note":"sklearn HistGradientBoostingClassifier, not XGBoost. SHAP not used; permutation importance plus WOE reason codes are provided."
    }
    out=root/"results"; out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    calibration_table(oo.default_12m.astype(int),preds[("champion","oot")]).to_csv(out/"calibration_oot.csv",index=False)
    decile_table(oo.default_12m.astype(int),preds[("champion","oot")]).to_csv(out/"decile_bad_capture_oot.csv",index=False)
    pd.DataFrame(policy).to_csv(out/"cutoff_policy_oot.csv",index=False)
    feature_psi(tr,oo).to_csv(out/"feature_psi_train_vs_oot.csv",index=False)
    vintage_table(df).to_csv(out/"vintage.csv",index=False)
    roll_rate_table(df).to_csv(out/"roll_rate_6m_to_12m.csv",index=False)
    fairness.to_csv(out/"fairness_by_segment_oot.csv",index=False)
    importance.to_csv(out/"permutation_importance_challenger.csv",index=False)
    pd.DataFrame([{"model":m,"split":s,**v} for m,dd in results.items() for s,v in dd.items()]).to_csv(out/"model_metrics.csv",index=False)
    md=["# Monitoring report (synthetic data)","","## Champion vs challenger (OOT)","",f"- Champion: AUC {results['champion']['oot']['auc']}, Gini {results['champion']['oot']['gini']}, KS {results['champion']['oot']['ks']}",f"- Challenger (HistGradientBoosting): AUC {results['challenger_hist_gradient_boosting']['oot']['auc']}, Gini {results['challenger_hist_gradient_boosting']['oot']['gini']}, KS {results['challenger_hist_gradient_boosting']['oot']['ks']}",f"- Score PSI train vs OOT: {summary['score_psi_train_vs_oot']} ( <0.10 stable, 0.10-0.25 investigate, >0.25 material shift )",f"- Calibration OOT: observed/expected bads {summary['calibration_oot']['oe_ratio']}, ECE {summary['calibration_oot']['ece']}, worst band gap {summary['calibration_oot']['mce']}, {summary['calibration_oot']['bands_mean_pd_outside_ci']} of {summary['calibration_oot']['bands']} bands with mean PD outside the 95% Wilson interval (see docs/calibration.md)","","See CSV files in this folder for calibration, deciles, cutoff policy, feature PSI, vintage, roll-rate and fairness tables.",""]
    (out/"monitoring_report.md").write_text("\n".join(md),encoding="utf-8")
    art=root/"artifacts"; art.mkdir(exist_ok=True)
    joblib.dump({"champion":champion,"challenger":challenger,"summary":summary},art/"model_bundle.joblib")
    return summary

if __name__=="__main__":
    print(json.dumps(run_pipeline(),indent=2))
