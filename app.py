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
NAVY, PANEL, PANEL2 = "#07111f", "#0e1b2e", "#12263f"
INK, MUTED, LINE = "#eef4ff", "#a9bcd6", "rgba(148,184,230,.18)"
CYAN, TEAL, GOLD, CORAL, VIOLET = "#22d3ee", "#2dd4bf", "#f5c451", "#fb7185", "#a78bfa"
PALETTE = [CYAN, TEAL, GOLD, CORAL, VIOLET]

st.set_page_config(page_title="PD Scorecard Monitoring · Sharad Kolse",
                   page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, [class*="css"] {{ font-family:'Inter',system-ui,sans-serif; }}
  .stApp {{ background:
      radial-gradient(900px 480px at 85% -10%, rgba(34,211,238,.16), transparent 60%),
      radial-gradient(700px 420px at -10% 10%, rgba(167,139,250,.12), transparent 55%),
      {NAVY}; color:{INK}; }}
  .block-container {{ max-width:1240px; padding:1.6rem 1.4rem 3rem; }}
  header[data-testid="stHeader"] {{ background:transparent; }}
  section[data-testid="stSidebar"] {{ background:#0a1728; border-right:1px solid {LINE}; }}
  section[data-testid="stSidebar"] * {{ color:{INK}; }}
  h1,h2,h3 {{ color:{INK}; letter-spacing:-.02em; }}
  p, li, label {{ color:{MUTED}; font-size:1rem; line-height:1.55; }}
  .hero {{ background:linear-gradient(135deg, rgba(18,38,63,.96), rgba(10,23,40,.92));
      border:1px solid {LINE}; border-radius:22px; padding:30px 32px 26px;
      box-shadow:0 24px 60px rgba(0,0,0,.35); margin-bottom:18px; }}
  .eyebrow {{ color:{CYAN}; font-weight:700; letter-spacing:.16em; font-size:.78rem;
      text-transform:uppercase; margin-bottom:10px; }}
  .hero h1 {{ font-size:clamp(2rem,4.5vw,3.4rem); line-height:1.05; margin:0 0 12px; font-weight:800; }}
  .hero h1 span {{ color:{CYAN}; }}
  .hero p {{ font-size:1.08rem; max-width:860px; margin:0; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }}
  .badge {{ border:1px solid rgba(45,212,191,.45); color:#99f6e4; background:rgba(45,212,191,.10);
      padding:6px 11px; border-radius:999px; font-size:.82rem; font-weight:600; }}
  .badge.gold {{ border-color:rgba(245,196,81,.5); color:#fde68a; background:rgba(245,196,81,.10); }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:18px 0 8px; }}
  .kpi {{ background:linear-gradient(160deg,{PANEL2},{PANEL}); border:1px solid {LINE};
      border-radius:18px; padding:20px; box-shadow:0 14px 34px rgba(0,0,0,.25); }}
  .kpi .label {{ color:{MUTED}; font-size:.82rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }}
  .kpi .value {{ color:{INK}; font-size:2.15rem; font-weight:800; line-height:1.15; margin:6px 0 4px; }}
  .kpi .note {{ color:{MUTED}; font-size:.92rem; }}
  .kpi .value.cyan{{color:{CYAN}}} .kpi .value.teal{{color:{TEAL}}}
  .kpi .value.gold{{color:{GOLD}}} .kpi .value.coral{{color:{CORAL}}}
  .section {{ margin:26px 0 6px; }}
  .section h2 {{ font-size:1.55rem; margin:0 0 4px; }}
  .section p {{ margin:0; }}
  .callout {{ background:rgba(34,211,238,.08); border:1px solid rgba(34,211,238,.35);
      border-left:4px solid {CYAN}; border-radius:14px; padding:16px 18px; margin:14px 0; color:{INK}; }}
  .callout b {{ color:{CYAN}; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:8px; flex-wrap:wrap; }}
  .stTabs [data-baseweb="tab"] {{ background:{PANEL}; border:1px solid {LINE}; border-radius:999px;
      padding:9px 16px; color:{MUTED}; font-weight:600; }}
  .stTabs [aria-selected="true"] {{ background:rgba(34,211,238,.16); color:{INK};
      border-color:rgba(34,211,238,.55); }}
  div[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:14px; overflow:hidden; }}
  .stButton>button, .stFormSubmitButton>button {{ background:linear-gradient(90deg,{CYAN},{TEAL});
      color:#04202b; border:0; border-radius:12px; font-weight:800; padding:.7rem 1.4rem; }}
  .stButton>button:hover, .stFormSubmitButton>button:hover {{ filter:brightness(1.08); color:#04202b; }}
  div[data-baseweb="select"]>div, div[data-baseweb="input"]>div,
  div[data-testid="stNumberInput"] input {{ background:{PANEL}; border-color:{LINE}; color:{INK}; border-radius:10px; }}
  .footer {{ color:{MUTED}; border-top:1px solid {LINE}; margin-top:34px; padding-top:16px; font-size:.92rem; }}
  @media (max-width:640px) {{ .hero{{padding:22px}} .block-container{{padding:1rem .8rem 2.4rem}} }}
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
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(14,27,46,.55)",
        font=dict(family="Inter", color=INK, size=13),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=PANEL2, font_color=INK, bordercolor=LINE),
    )
    fig.update_xaxes(gridcolor="rgba(148,184,230,.10)", zeroline=False,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="rgba(148,184,230,.12)", zeroline=False,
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
    st.markdown("### ◈ Risk Portfolio")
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
                    line=dict(color=CORAL, width=3), marker=dict(size=8))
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
            "Mean PD should track observed bad rate by band. Large gaps mean "
            "the score ranks well but prices risk wrong.")
    if not calibration.empty:
        fig = go.Figure()
        fig.add_scatter(x=calibration["mean_pd"] * 100,
                        y=calibration["bad_rate"] * 100, mode="lines+markers",
                        name="Observed", line=dict(color=CYAN, width=3),
                        marker=dict(size=9))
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
