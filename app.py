"""Premium Streamlit dashboard: Credit Risk PD Scorecard + Monitoring.

Synthetic portfolio demonstration by Sharad Kolse. Results are read from the
committed results/ artifacts; the applicant scorer uses the existing model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from pd_scorecard.scoring import score_applicant  # noqa: E402

# ---------------------------------------------------------------- design ----
NAVY, PANEL, PANEL2 = "#ffffff", "#f5f5f7", "#ffffff"
INK, MUTED, LINE = "#1d1d1f", "#424245", "#d2d2d7"
# Apple chart palette: blue, light blue, greys only
CYAN, TEAL, GOLD, CORAL, VIOLET = "#0066cc", "#64b5f6", "#86868b", "#424245", "#86868b"
PALETTE = [CYAN, VIOLET, TEAL, CORAL, GOLD]

st.set_page_config(page_title="PD Scorecard Monitoring · Sharad Kolse",
                   layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display",
      Inter, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stApp { background: #ffffff; color: #1d1d1f; }
  .block-container { max-width: 1100px; padding: 2.5rem 1.5rem 4rem; }
  header[data-testid="stHeader"] { background: rgba(255,255,255,.82); }
  section[data-testid="stSidebar"] { background: #f5f5f7; border-right: 1px solid #d2d2d7; }
  section[data-testid="stSidebar"] * { color: #1d1d1f; }
  h1, h2, h3 { color: #1d1d1f; letter-spacing: -.02em; font-weight: 700; }
  p, li, label { color: #424245; font-size: 1rem; line-height: 1.55; }
  a { color: #0066cc; }

  .hero { background: #ffffff; padding: 2.5rem 0 1.5rem; margin-bottom: 1rem; }
  .eyebrow { color: #424245; font-weight: 600; font-size: .95rem; margin-bottom: .75rem; }
  .hero h1 { font-size: clamp(2.4rem, 5vw, 3.8rem); line-height: 1.06; letter-spacing: -.03em; margin: 0 0 1rem; }
  .hero h1 { color: #1d1d1f; }
  .hero h1 span { color: #1d1d1f; }
  .hero p { color: #424245; }
  .hero p { font-size: 1.2rem; line-height: 1.5; max-width: 780px; margin: 0; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.5rem; }
  .badge { background: #f5f5f7; color: #424245; padding: 6px 14px; border-radius: 980px; font-size: .85rem; }
  .badge.gold { background: #f5f5f7; color: #424245; }

  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 1.5rem 0 .5rem; }
  .kpi { background: #f5f5f7; border-radius: 20px; padding: 24px; }
  .kpi .label { color: #424245; font-size: .9rem; font-weight: 600; }
  .kpi .value { color: #1d1d1f; font-size: 2.2rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.12; margin: 6px 0 4px; }
  .kpi .note { color: #424245; font-size: .92rem; }
  .kpi .value.cyan, .kpi .value.teal, .kpi .value.gold, .kpi .value.coral { color: #1d1d1f; }

  .section { margin: 2.5rem 0 .5rem; }
  .section h2 { font-size: 1.8rem; margin: 0 0 6px; }
  .section p { margin: 0; max-width: 760px; }

  .callout { background: #f5f5f7; border-radius: 18px; padding: 20px 24px; margin: 1.25rem 0; color: #1d1d1f; line-height: 1.55; }
  .callout b { color: #1d1d1f; }

  .stTabs [data-baseweb="tab-list"] { gap: 4px; flex-wrap: wrap; background: #f5f5f7; border-radius: 980px; padding: 4px; width: fit-content; max-width: 100%; }
  .stTabs [data-baseweb="tab"] { background: transparent; border: 0; border-radius: 980px;
    padding: 8px 16px; color: #424245; font-weight: 500; }
  .stTabs [data-baseweb="tab"] p { color: #424245 !important; }
  .stTabs [aria-selected="true"] { background: #e8e8ed !important; color: #1d1d1f !important; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
  .stTabs [aria-selected="true"] p { color: #1d1d1f !important; font-weight: 600; }

  div[data-testid="stDataFrame"] { border: 1px solid #d2d2d7; border-radius: 16px; overflow: hidden; }

  .stButton > button, .stFormSubmitButton > button {
    background: #0066cc; color: #ffffff; border: 0; border-radius: 980px;
    font-weight: 500; padding: .65rem 1.5rem;
  }
  .stButton > button:hover, .stFormSubmitButton > button:hover { background: #0077ed; color: #ffffff; }

  div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
  div[data-testid="stNumberInput"] input {
    background: #ffffff; border-color: #d2d2d7; color: #1d1d1f; border-radius: 12px;
  }
  .footer { color: #424245; border-top: 1px solid #d2d2d7; margin-top: 3rem; padding-top: 1.25rem; font-size: .9rem; }
  @media (max-width: 640px) { .block-container { padding: 1.5rem 1rem 3rem; } .hero { padding-top: 1.5rem; } }
</style>
""", unsafe_allow_html=True)


def kpis(cards: list[tuple[str, str, str, str]]) -> None:
    html = "".join(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value {cls}">{value}</div><div class="note">{note}</div></div>'
        for label, value, note, cls in cards)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def section(title: str, sub: str) -> None:
    st.markdown(f'<div class="section"><h2>{title}</h2><p>{sub}</p></div>',
                unsafe_allow_html=True)


def chart(fig: go.Figure, height: int = 380) -> None:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="-apple-system, BlinkMacSystemFont, Inter, sans-serif", color=INK, size=13),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=LINE),
    )
    fig.update_xaxes(gridcolor="#e8e8ed", zeroline=False,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#e8e8ed", zeroline=False,
                     tickfont=dict(color=MUTED))
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False, "responsive": True})


def load_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


summary = json.loads((RESULTS / "summary.json").read_text())
metrics = load_csv("model_metrics.csv")
cutoff = load_csv("cutoff_policy_oot.csv")
deciles = load_csv("decile_bad_capture_oot.csv")
psi = load_csv("feature_psi_train_vs_oot.csv")
fairness = load_csv("fairness_by_segment_oot.csv")
calibration = load_csv("calibration_oot.csv")
oot = summary["metrics"]["champion"]["oot"]
cut10 = cutoff.iloc[(cutoff["pd_cutoff"] - 0.10).abs().idxmin()]

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.markdown("### Risk Portfolio")
    st.markdown("**Sharad Kolse**  \nSenior Data Scientist · Credit Risk")
    st.divider()
    split = st.selectbox("Validation split", ["oot", "test", "train"],
                         format_func=lambda s: {"oot": "Out-of-time (OOT)",
                                                "test": "Test", "train": "Train"}[s])
    cutoff_choice = st.slider("Policy cutoff — max PD", 0.03, 0.20, 0.10, 0.01,
                              format="%.2f")
    st.divider()
    st.markdown("**What this proves**")
    st.markdown("- WOE scorecard vs ML challenger\n"
                "- Reject inference for selection bias\n"
                "- Cutoff, calibration & PSI monitoring\n"
                "- Fairness and decline reason codes")
    st.caption("Synthetic data only. No real customer, bureau, AECB or SIMAH data.")

# ------------------------------------------------------------------- hero ---
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Credit risk · PD scorecard · Model monitoring</div>
  <h1>Approve more good applicants.<br><span>Keep bad rate under control.</span></h1>
  <p>An end-to-end probability-of-default scorecard built like production risk work:
     SQL feature mart, WOE/logistic champion, gradient-boosting challenger, reject
     inference, cutoff policy, calibration, PSI drift monitoring and a scoring API.</p>
  <div class="badges">
    <span class="badge">Synthetic data — honestly labelled</span>
    <span class="badge gold">60,000 applications</span>
    <span class="badge">Train / test / out-of-time validation</span>
    <span class="badge">By Sharad Kolse</span>
  </div>
</div>
""", unsafe_allow_html=True)

kpis([
    ("Champion AUC · OOT", f"{oot['auc']:.3f}", "Ranking power out-of-time", "cyan"),
    ("Champion KS · OOT", f"{oot['ks']:.3f}", "Separation of good vs bad", "teal"),
    ("Score PSI", f"{summary['score_psi_train_vs_oot']:.4f}", "Train vs OOT — stable", "gold"),
    ("At 10% PD cutoff", f"{cut10['approval_rate_all_applicants']:.1%}",
     f"approved · {cut10['accepted_booked_bad_rate']:.2%} accepted bad rate", "coral"),
])

tabs = st.tabs(["Model performance", "Cutoff & capture", "Monitoring",
                "Fairness", "Score an applicant"])

# ------------------------------------------------------------- performance --
with tabs[0]:
    section("Champion vs challenger",
            "The interpretable WOE scorecard wins out-of-time. The challenger "
            "overfits the training window — exactly why OOT validation matters.")
    view = metrics[metrics["split"] == split].copy()
    labels = {"champion": "Champion · WOE logistic",
              "challenger_hist_gradient_boosting": "Challenger · HistGradientBoosting",
              "champion_reject_inference": "Champion + reject inference"}
    view["Model"] = view["model"].map(labels).fillna(view["model"])
    fig = go.Figure()
    for i, metric in enumerate(["auc", "gini", "ks"]):
        fig.add_bar(name=metric.upper(), x=view["Model"], y=view[metric],
                    marker_color=PALETTE[i],
                    text=[f"{v:.3f}" for v in view[metric]],
                    textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 0.85], title="Score"))
    chart(fig)

    table = view[["Model", "auc", "gini", "ks", "n", "bad_rate", "mean_pd"]].rename(
        columns={"auc": "AUC", "gini": "Gini", "ks": "KS", "n": "Booked n",
                 "bad_rate": "Bad rate", "mean_pd": "Mean PD"})
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "AUC": st.column_config.NumberColumn(format="%.3f"),
        "Gini": st.column_config.NumberColumn(format="%.3f"),
        "KS": st.column_config.NumberColumn(format="%.3f"),
        "Booked n": st.column_config.NumberColumn(format="%d"),
        "Bad rate": st.column_config.NumberColumn(format="%.2%"),
        "Mean PD": st.column_config.NumberColumn(format="%.2%"),
    })
    st.markdown('<div class="callout"><b>The call:</b> keep the WOE logistic '
                'scorecard as champion. It is interpretable, gives decline reason '
                'codes, and beats the challenger where it counts — out-of-time.</div>',
                unsafe_allow_html=True)

# ------------------------------------------------------------ cutoff tab ----
with tabs[1]:
    section("Cutoff policy — approval vs bad rate",
            "Every cutoff is a business trade-off. Move the sidebar cutoff to "
            "see the nearest tested policy point.")
    nearest = cutoff.iloc[(cutoff["pd_cutoff"] - cutoff_choice).abs().idxmin()]
    kpis([
        ("Selected cutoff", f"PD ≤ {nearest['pd_cutoff']:.0%}", "Nearest tested point", "cyan"),
        ("Approval rate", f"{nearest['approval_rate_all_applicants']:.1%}",
         "Of all OOT applicants", "teal"),
        ("Accepted bad rate", f"{nearest['accepted_booked_bad_rate']:.2%}",
         "Booked accounts under cutoff", "coral"),
    ])
    fig = go.Figure()
    fig.add_scatter(x=cutoff["pd_cutoff"] * 100,
                    y=cutoff["approval_rate_all_applicants"] * 100,
                    name="Approval rate %", mode="lines+markers",
                    line=dict(color=CYAN, width=3), marker=dict(size=8))
    fig.add_scatter(x=cutoff["pd_cutoff"] * 100,
                    y=cutoff["accepted_booked_bad_rate"] * 100,
                    name="Accepted bad rate %", mode="lines+markers",
                    line=dict(color=CORAL, width=3, dash="dash"), marker=dict(size=8))
    fig.add_vline(x=nearest["pd_cutoff"] * 100, line_dash="dash", line_color=GOLD)
    fig.update_layout(xaxis_title="PD cutoff %", yaxis_title="%")
    chart(fig)

    section("Decile bad capture",
            "Riskiest decile first. A useful score concentrates bads at the top.")
    fig = go.Figure()
    fig.add_bar(x=deciles["decile"], y=deciles["bad_rate"] * 100,
                name="Bad rate %", marker_color=CORAL)
    fig.add_scatter(x=deciles["decile"], y=deciles["bad_capture_pct"],
                    name="Cumulative bad capture %", mode="lines+markers",
                    line=dict(color=CYAN, width=3), yaxis="y2")
    fig.update_layout(xaxis_title="Risk decile (1 = riskiest)",
                      yaxis_title="Bad rate %",
                      yaxis2=dict(title="Bad capture %", overlaying="y", side="right",
                                  gridcolor="rgba(0,0,0,0)"))
    chart(fig)
    st.dataframe(deciles, hide_index=True, use_container_width=True, column_config={
        "bad_rate": st.column_config.NumberColumn("Bad rate", format="%.2%"),
        "mean_pd": st.column_config.NumberColumn("Mean PD", format="%.2%"),
        "bad_capture_pct": st.column_config.NumberColumn("Bad capture %", format="%.1f"),
    })

# ----------------------------------------------------------- monitoring tab -
with tabs[2]:
    section("Monitoring — is the score still stable?",
            "PSI below 0.10 is stable, 0.10–0.25 needs watching, above 0.25 "
            "needs action. Every feature here is comfortably stable.")
    psi_sorted = psi.sort_values("psi")
    fig = go.Figure(go.Bar(
        x=psi_sorted["psi"], y=psi_sorted["feature"], orientation="h",
        marker_color=[CORAL if v >= 0.25 else GOLD if v >= 0.10 else TEAL
                      for v in psi_sorted["psi"]],
        text=[f"{v:.4f}" for v in psi_sorted["psi"]], textposition="outside"))
    fig.add_vline(x=0.10, line_dash="dash", line_color=GOLD)
    fig.update_layout(xaxis_title="Feature PSI · train vs OOT")
    chart(fig, height=420)

    section("Calibration — predicted vs observed",
            "Mean PD should track observed bad rate by band. Whiskers are "
            "the 95% Wilson interval: a band whose whiskers miss the "
            "diagonal is miscalibrated beyond binomial noise.")
    if not calibration.empty:
        fig = go.Figure()
        error_y = None
        if {"bad_rate_ci_low", "bad_rate_ci_high"}.issubset(calibration.columns):
            error_y = dict(type="data", symmetric=False,
                           array=(calibration["bad_rate_ci_high"] - calibration["bad_rate"]) * 100,
                           arrayminus=(calibration["bad_rate"] - calibration["bad_rate_ci_low"]) * 100)
        fig.add_scatter(x=calibration["mean_pd"] * 100,
                        y=calibration["bad_rate"] * 100, mode="lines+markers",
                        name="Observed", line=dict(color=CYAN, width=3),
                        marker=dict(size=9), error_y=error_y)
        top = max(calibration["mean_pd"].max(), calibration["bad_rate"].max()) * 100
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect",
                        line=dict(color=MUTED, dash="dash"))
        fig.update_layout(xaxis_title="Mean predicted PD %",
                          yaxis_title="Observed bad rate %")
        chart(fig)

# ------------------------------------------------------------- fairness tab -
with tabs[3]:
    section("Fairness by segment",
            "Approval, PD and observed bad rate side by side at a 10% PD cutoff. "
            "Differences must be explainable by risk, not hidden bias.")
    fair = fairness.copy()
    fig = go.Figure()
    fig.add_bar(name="Approval rate %", x=fair["segment"],
                y=fair["approval_rate_at_10pct_pd"] * 100, marker_color=CYAN)
    fig.add_bar(name="Observed bad rate %", x=fair["segment"],
                y=fair["observed_bad_rate_booked"] * 100, marker_color=CORAL)
    fig.update_layout(barmode="group", yaxis_title="%")
    chart(fig)
    st.dataframe(fair, hide_index=True, use_container_width=True, column_config={
        "approval_rate_at_10pct_pd": st.column_config.NumberColumn(
            "Approval @10% PD", format="%.1%"),
        "mean_pd": st.column_config.NumberColumn("Mean PD", format="%.2%"),
        "mean_score": st.column_config.NumberColumn("Mean score", format="%.0f"),
        "observed_bad_rate_booked": st.column_config.NumberColumn(
            "Observed bad rate", format="%.2%"),
    })

# --------------------------------------------------------------- scorer tab -
with tabs[4]:
    section("Score an applicant",
            "Live champion scorecard. Decision bands: approve ≤ 8% PD, "
            "manual review ≤ 15%, decline above.")
    with st.form("score"):
        left, right = st.columns(2)
        with left:
            segment = st.selectbox("Segment", ["salaried_prime", "salaried_mass",
                                               "self_employed", "thin_file"])
            monthly_income = st.number_input("Monthly income", 1000, 60000, 8500, step=500)
            employment_tenure_months = st.number_input(
                "Employment tenure (months)", 0, 240, 42)
            bureau_tenure_months = st.number_input("Bureau tenure (months)", 0, 300, 72)
            utilisation = st.slider("Utilisation", 0.0, 1.15, 0.42, 0.01)
            enquiries_6m = st.number_input("Enquiries (6m)", 0, 12, 2)
        with right:
            dpd_30_12m = st.number_input("30+ DPD count (12m)", 0, 8, 0)
            dpd_90_24m = st.number_input("90+ DPD count (24m)", 0, 5, 0)
            loan_amount = st.number_input("Loan amount", 5000, 350000, 60000, step=5000)
            loan_tenure_months = st.selectbox("Loan tenure (months)",
                                              [12, 24, 36, 48, 60], index=2)
            debt_burden_ratio = st.slider("Debt burden ratio", 0.0, 1.2, 0.38, 0.01)
            income_stability = st.slider("Income stability", 0.0, 1.0, 0.82, 0.01)
        submitted = st.form_submit_button("Score applicant")

    if submitted:
        result = score_applicant({
            "segment": segment, "monthly_income": monthly_income,
            "employment_tenure_months": employment_tenure_months,
            "bureau_tenure_months": bureau_tenure_months,
            "utilisation": utilisation, "enquiries_6m": int(enquiries_6m),
            "dpd_30_12m": int(dpd_30_12m), "dpd_90_24m": int(dpd_90_24m),
            "loan_amount": loan_amount,
            "loan_tenure_months": int(loan_tenure_months),
            "debt_burden_ratio": debt_burden_ratio,
            "income_stability": income_stability,
        })
        decision = result["decision"].replace("_", " ").title()
        colour = "teal" if decision == "Approve" else \
            "gold" if decision == "Manual Review" else "coral"
        kpis([
            ("Probability of default", f"{result['pd']:.2%}", "12-month PD", "cyan"),
            ("Score", str(result["score"]), "Higher is safer", "gold"),
            ("Decision band", decision, "Policy outcome", colour),
        ])
        st.markdown("**Top reason codes**")
        reasons = result.get("reason_codes") or []
        if isinstance(reasons, dict):
            reasons = [f"{k}: {v}" for k, v in reasons.items()]
        for reason in list(reasons)[:5]:
            st.markdown(f"- {reason}")

st.markdown(
    '<div class="footer">Built by <b>Sharad Kolse</b> · Senior Data Scientist, '
    'Credit Risk · Synthetic data only — no real customer, bureau, AECB or '
    'SIMAH data. Portfolio demonstration, not a lending decision system.</div>',
    unsafe_allow_html=True)
