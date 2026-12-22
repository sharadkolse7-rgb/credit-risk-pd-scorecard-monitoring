"""FastAPI scoring service. Run: uvicorn api.main:app --reload"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fastapi import FastAPI
from pydantic import BaseModel, Field
from pd_scorecard.scoring import score_applicant
app=FastAPI(title="PD Scorecard API",version="1.0.0",description="Synthetic-data portfolio demo. Not for real lending decisions.")
class Applicant(BaseModel):
    segment: str = Field(examples=["salaried_mass"])
    monthly_income: float = Field(gt=0, examples=[8500])
    employment_tenure_months: float = Field(ge=0, examples=[42])
    bureau_tenure_months: float = Field(ge=0, examples=[72])
    utilisation: float = Field(ge=0, le=1.5, examples=[0.42])
    enquiries_6m: int = Field(ge=0, examples=[2])
    dpd_30_12m: int = Field(ge=0, examples=[0])
    dpd_90_24m: int = Field(ge=0, examples=[0])
    loan_amount: float = Field(gt=0, examples=[60000])
    loan_tenure_months: int = Field(gt=0, examples=[36])
    debt_burden_ratio: float = Field(ge=0, le=1.5, examples=[0.38])
    income_stability: float = Field(ge=0, le=1, examples=[0.82])
@app.get("/health")
def health(): return {"status":"ok","data":"synthetic demo"}
@app.post("/score")
def score(applicant: Applicant): return score_applicant(applicant.model_dump())
