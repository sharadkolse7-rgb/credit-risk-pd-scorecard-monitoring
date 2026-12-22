from fastapi.testclient import TestClient
from api.main import app
client=TestClient(app)

def test_health():
    r=client.get("/health"); assert r.status_code==200; assert r.json()["status"]=="ok"

def test_score():
    payload={"segment":"salaried_mass","monthly_income":8500,"employment_tenure_months":42,"bureau_tenure_months":72,"utilisation":0.42,"enquiries_6m":2,"dpd_30_12m":0,"dpd_90_24m":0,"loan_amount":60000,"loan_tenure_months":36,"debt_burden_ratio":0.38,"income_stability":0.82}
    r=client.post("/score",json=payload); assert r.status_code==200
    body=r.json(); assert 0<body["pd"]<1; assert body["decision"] in {"approve","manual_review","decline"}
