"""ADEGuard — Advanced Home Page"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="ADEGuard — ADE Intelligence Platform", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

def hex_to_rgba(hex_color: str, alpha: float = 0.12) -> str:
    """Convert a hex color string to an rgba() string safe for Plotly fillcolor.
    Supports 6-digit hex (e.g. '#10b981') and returns 'rgba(r,g,b,alpha)'.
    Falls back to the original value if parsing fails."""
    try:
        h = hex_color.lstrip("#")
        if len(h) == 6:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"
    except (ValueError, AttributeError):
        pass
    return hex_color

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
t = apply_theme()

SEVER_COLOR = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<h2 style='color:{t['TEAL']};margin-bottom:2px'>🛡️ ADEGuard</h2>",unsafe_allow_html=True)
    st.markdown(f"<p style='color:{t['TEXT_S']};font-size:.8rem;margin-top:0'>v2.0 · CureviaAI</p>",unsafe_allow_html=True)
    st.markdown("---")
    theme_sidebar(t)
    st.markdown("---")
    nav_sidebar(t)
    st.markdown("---")
    use_transformer = st.toggle("⚡ BioBERT NER", value=False)
    st.session_state["use_transformer"] = use_transformer
    st.markdown("---")
    st.markdown(f"<p style='font-size:.72rem;color:{t['TEXT_M']}'>Built by <b>Peter Pandey</b><br>CureviaAI · 2025</p>",unsafe_allow_html=True)

# ── Data ─────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600)
def load_data():
    try:
        from utils.data_utils import load_all_data, get_summary_stats
        df=load_all_data(); return df, get_summary_stats(df)
    except: return pd.DataFrame(), {}

df, stats = load_data()

# ── Hero ─────────────────────────────────────────────────────────────────────
col_h, col_badge = st.columns([3,1])
with col_h:
    st.markdown("""
<div style="background:linear-gradient(135deg,#3b82f6,#06b6d4,#10b981);-webkit-background-clip:text;
-webkit-text-fill-color:transparent;background-clip:text;font-size:3rem;font-weight:800;line-height:1.1;margin-bottom:6px">
🛡️ ADEGuard
</div>
<div style="font-size:1.1rem;color:#94a3b8;margin-bottom:4px;font-weight:400">
AI-Powered Adverse Drug Event Detection · Clustering · Severity Classification
</div>
<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
<span style="background:#1e3a5f;color:#93c5fd;border-radius:20px;padding:3px 12px;font-size:.78rem;font-weight:600">🤖 BioBERT NER</span>
<span style="background:#1a3020;color:#6ee7b7;border-radius:20px;padding:3px 12px;font-size:.78rem;font-weight:600">🔵 HDBSCAN Clustering</span>
<span style="background:#3d0000;color:#fca5a5;border-radius:20px;padding:3px 12px;font-size:.78rem;font-weight:600">⚖️ Severity AI</span>
<span style="background:#2d1a40;color:#c4b5fd;border-radius:20px;padding:3px 12px;font-size:.78rem;font-weight:600">💡 SHAP/LIME XAI</span>
</div>
""", unsafe_allow_html=True)
with col_badge:
    sev_pct = stats.get("severe_pct",0)
    color = "#ef4444" if sev_pct > 20 else "#f59e0b" if sev_pct > 10 else "#10b981"
    st.markdown(f"""
<div style="background:{t['BG_CARD']};border:2px solid {color};border-radius:16px;padding:20px;text-align:center;margin-top:8px">
<div style="font-size:2.5rem;font-weight:800;color:{color};font-family:monospace">{sev_pct:.1f}%</div>
<div style="font-size:.78rem;color:{t['TEXT_S']};text-transform:uppercase;letter-spacing:.08em;margin-top:4px">Severe Rate</div>
<div style="font-size:.7rem;color:{t['TEXT_M']};margin-top:2px">of all reports</div>
</div>""", unsafe_allow_html=True)

st.markdown("---")

# ── KPI Row ──────────────────────────────────────────────────────────────────
sev_dist = stats.get("severity_dist",{})
total    = stats.get("total_reports",0)
avg_age  = stats.get("avg_age",0)

kpis = [
    (total,                                                           "#3b82f6","📋","Total Reports","All VAERS-style records"),
    (sev_dist.get("Mild",0),                                          "#10b981","🟢","Mild Cases","Low-risk events"),
    (sev_dist.get("Moderate",0),                                      "#f59e0b","🟡","Moderate Cases","Medical attention needed"),
    (sev_dist.get("Severe",0),                                        "#ef4444","🔴","Severe Cases","Hospitalization required"),
    (sev_dist.get("Life-Threatening",0),                              "#8b5cf6","🚨","Critical Cases","ICU / life-threatening"),
    (avg_age,                                                          "#06b6d4","👤","Avg Age","Mean patient age (yrs)"),
]
cols = st.columns(6)
for col,(val,color,icon,label,sub) in zip(cols,kpis):
    with col:
        st.markdown(f"""
<div class="card card-hover" style="text-align:center;padding:16px 10px">
<div style="font-size:1.5rem;margin-bottom:4px">{icon}</div>
<div style="font-size:1.9rem;font-weight:800;font-family:monospace;color:{color}">{val:,}</div>
<div style="font-size:.75rem;font-weight:600;color:{t['TEXT']};margin-top:4px">{label}</div>
<div style="font-size:.68rem;color:{t['TEXT_S']};margin-top:2px">{sub}</div>
</div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Charts Row 1 ─────────────────────────────────────────────────────────────
c1,c2,c3 = st.columns(3)

with c1:
    st.markdown(f'<p class="section-header">Severity Distribution</p>',unsafe_allow_html=True)
    if not df.empty and "severity" in df.columns:
        sc=df["severity"].value_counts().reset_index(); sc.columns=["Severity","Count"]
        fig=px.pie(sc,names="Severity",values="Count",color="Severity",color_discrete_map=SEVER_COLOR,hole=0.58)
        fig.update_layout(paper_bgcolor=t["PLOT_P"],font_color=t["TEXT_S"],
                          legend=dict(bgcolor="rgba(0,0,0,0)"),margin=dict(t=5,b=5,l=5,r=5),height=280)
        fig.update_traces(textfont_color="white",textinfo="percent+label")
        st.plotly_chart(fig,use_container_width=True)

with c2:
    st.markdown(f'<p class="section-header">Age Group Breakdown</p>',unsafe_allow_html=True)
    if not df.empty and "age_group" in df.columns:
        AGE_ORDER=["Infant","Pediatric","Adolescent","Young Adult","Adult","Elderly"]
        ac=df["age_group"].value_counts().reindex(AGE_ORDER,fill_value=0).reset_index()
        ac.columns=["Age Group","Count"]
        fig2=px.bar(ac,x="Count",y="Age Group",orientation="h",
                    color="Count",color_continuous_scale=["#1e3a5f","#3b82f6","#06b6d4"])
        fig2.update_layout(paper_bgcolor=t["PLOT_P"],plot_bgcolor=t["PLOT_B"],font_color=t["TEXT_S"],
                           xaxis=dict(gridcolor=t["GRID"]),yaxis=dict(gridcolor=t["GRID"]),
                           coloraxis_showscale=False,margin=dict(t=5,b=5,l=5,r=5),height=280)
        st.plotly_chart(fig2,use_container_width=True)

with c3:
    st.markdown(f'<p class="section-header">Severity Radar</p>',unsafe_allow_html=True)
    if not df.empty and "age_group" in df.columns:
        AGE_ORDER=["Infant","Pediatric","Adolescent","Young Adult","Adult","Elderly"]
        sev_age=pd.crosstab(df["age_group"],df["severity"])
        for s in ["Mild","Moderate","Severe","Life-Threatening"]:
            if s not in sev_age.columns: sev_age[s]=0
        severe_by_age=(sev_age.get("Severe",0)+sev_age.get("Life-Threatening",0)).reindex(AGE_ORDER,fill_value=0)
        fig3=go.Figure(go.Scatterpolar(r=severe_by_age.values,theta=AGE_ORDER,fill="toself",
                                       line_color="#ef4444",fillcolor="rgba(239,68,68,0.2)"))
        fig3.update_layout(polar=dict(bgcolor=t["BG_CARD"],
                           radialaxis=dict(visible=True,gridcolor=t["GRID"],color=t["TEXT_S"]),
                           angularaxis=dict(color=t["TEXT_S"])),
                           paper_bgcolor=t["PLOT_P"],font_color=t["TEXT_S"],
                           margin=dict(t=20,b=10,l=20,r=20),height=280,showlegend=False)
        st.plotly_chart(fig3,use_container_width=True)

# ── Charts Row 2 ─────────────────────────────────────────────────────────────
c4,c5 = st.columns([2,1])

with c4:
    st.markdown(f'<p class="section-header">📈 ADE Reporting Trend 2020–2025</p>',unsafe_allow_html=True)
    np.random.seed(42)
    months=pd.date_range("2020-01",periods=60,freq="ME")
    fig4=go.Figure()
    trend_data=[
        ("Mild",    "#10b981", 25, 40),
        ("Moderate","#f59e0b", 10, 18),
        ("Severe",  "#ef4444",  4,  9),
    ]
    for label,color,base,growth in trend_data:
        y=np.random.poisson(base,60)+np.linspace(2,growth,60).astype(int)
        fig4.add_trace(go.Scatter(x=months,y=y,name=label,line=dict(color=color,width=2.5),
                                  fill="tozeroy",fillcolor=hex_to_rgba(color,0.12),mode="lines"))
    fig4.add_vrect(x0="2021-01-01",x1="2021-06-01",fillcolor="rgba(59,130,246,0.1)",line_width=0,annotation_text="Vaccine rollout",annotation_position="top left",annotation_font_color=t["TEXT_S"])
    fig4.update_layout(paper_bgcolor=t["PLOT_P"],plot_bgcolor=t["PLOT_B"],font_color=t["TEXT_S"],
                       xaxis=dict(gridcolor=t["GRID"],title="Month"),yaxis=dict(gridcolor=t["GRID"],title="Reports"),
                       legend=dict(bgcolor="rgba(0,0,0,0.2)"),hovermode="x unified",height=280,margin=dict(t=10,b=5))
    st.plotly_chart(fig4,use_container_width=True)

with c5:
    st.markdown(f'<p class="section-header">🔥 Severity Heatmap</p>',unsafe_allow_html=True)
    if not df.empty:
        AGE_ORDER=["Infant","Pediatric","Adolescent","Young Adult","Adult","Elderly"]
        pivot=pd.crosstab(df["age_group"],df["severity"])
        for s in ["Mild","Moderate","Severe","Life-Threatening"]:
            if s not in pivot.columns: pivot[s]=0
        pivot=pivot[["Mild","Moderate","Severe","Life-Threatening"]].reindex([a for a in AGE_ORDER if a in pivot.index])
        fig5=px.imshow(pivot,color_continuous_scale="RdYlGn_r",text_auto=True,aspect="auto")
        fig5.update_layout(paper_bgcolor=t["PLOT_P"],plot_bgcolor=t["PLOT_B"],font_color=t["TEXT_S"],
                           margin=dict(t=5,b=5,l=5,r=5),height=280,coloraxis_showscale=False)
        st.plotly_chart(fig5,use_container_width=True)

st.markdown("---")

# ── Quick Analyze ─────────────────────────────────────────────────────────────
st.markdown(f'<p class="section-header">⚡ Quick Analyze</p>',unsafe_allow_html=True)
st.markdown(f'<div class="info-box">Paste any clinical narrative below for instant ADE extraction + severity classification.</div>',unsafe_allow_html=True)

qa_col1, qa_col2 = st.columns([3,1])
with qa_col1:
    quick_text = st.text_area("Clinical narrative:",
        "72-year-old male received Moderna mRNA-1273 vaccine. Within 15 minutes developed anaphylaxis with hypotension. Administered epinephrine. Admitted to ICU.",
        height=100, label_visibility="collapsed")
    quick_age = st.number_input("Age", 0, 120, 72, label_visibility="collapsed")
with qa_col2:
    st.markdown("<br>",unsafe_allow_html=True)
    analyze_btn = st.button("🔍 Analyze Now", type="primary", use_container_width=True)
    st.markdown(f'<p style="font-size:.72rem;color:{t['TEXT_M']};text-align:center;margin-top:4px">Runs NER + Severity<br>+ Explanation</p>',unsafe_allow_html=True)

if analyze_btn and quick_text.strip():
    with st.spinner("Analyzing..."):
        from utils.ner_module import extract_entities
        from utils.severity import ensemble_classify
        from utils.explainability import get_explanation_summary
        ner_result = extract_entities(quick_text, age=quick_age)
        sev_result = ensemble_classify(quick_text, age=quick_age)
        exp_result = get_explanation_summary(quick_text, sev_result.severity, quick_age)

    qa1,qa2,qa3,qa4,qa5 = st.columns(5)
    qa1.metric("ADE Entities",  len([e for e in ner_result.entities if e.label=="ADE"]))
    qa2.metric("DRUG Entities", len([e for e in ner_result.entities if e.label=="DRUG"]))
    qa3.metric("Age Group",     ner_result.age_group)
    qa4.metric("Severity",      sev_result.severity)
    qa5.metric("Confidence",    f"{sev_result.confidence:.0%}")

    color=SEVER_COLOR.get(sev_result.severity,"#94a3b8")
    st.markdown(f'<div style="background:{t['BG_CARD']};border:1px solid {color};border-radius:10px;padding:14px;margin-top:8px;line-height:2.4">{exp_result["highlight_html"]}</div>',unsafe_allow_html=True)
    reasons_html="".join(f'<div style="background:{t['BG_CARD2']};border-left:3px solid #3b82f6;border-radius:4px;padding:6px 12px;margin:4px 0;font-size:.88rem">{r}</div>' for r in exp_result["reasons"])
    st.markdown(reasons_html,unsafe_allow_html=True)

st.markdown("---")

# ── Pipeline Visual ────────────────────────────────────────────────────────────
st.markdown(f'<p class="section-header">🔄 ADEGuard System Pipeline</p>',unsafe_allow_html=True)
steps=[("📄","Raw VAERS\nNarratives","#3b82f6"),("🏷️","Gold Data\nAnnotation","#10b981"),
       ("🔍","Weak\nSupervision","#06b6d4"),("🤖","BioBERT\nNER","#8b5cf6"),
       ("🔵","HDBSCAN\nClustering","#f59e0b"),("⚖️","Severity\nEnsemble","#ef4444"),
       ("💡","SHAP/LIME\nXAI","#06b6d4"),("📊","Streamlit\nDashboard","#10b981")]
cols=st.columns(len(steps))
for col,(icon,label,color) in zip(cols,steps):
    with col:
        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {color};border-radius:10px;padding:12px 6px;text-align:center"><div style="font-size:1.6rem">{icon}</div><div style="font-size:.7rem;color:{color};font-weight:600;margin-top:4px;line-height:1.3">{label}</div></div>',unsafe_allow_html=True)

st.markdown("---")

# ── Drug Safety Signals ────────────────────────────────────────────────────────
st.markdown(f'<p class="section-header">💊 Drug Safety Signal Leaderboard</p>',unsafe_allow_html=True)
signals={"Pfizer-BioNTech":{"Mild":42,"Moderate":18,"Severe":7,"Life-Threatening":2},
         "Moderna mRNA-1273":{"Mild":38,"Moderate":21,"Severe":8,"Life-Threatening":1},
         "J&J Janssen":{"Mild":15,"Moderate":12,"Severe":9,"Life-Threatening":4},
         "AstraZeneca":{"Mild":28,"Moderate":14,"Severe":6,"Life-Threatening":2},
         "Novavax":{"Mild":20,"Moderate":8,"Severe":3,"Life-Threatening":0},
         "Influenza":{"Mild":35,"Moderate":9,"Severe":2,"Life-Threatening":0}}
sig_df=pd.DataFrame(signals).T.reset_index(); sig_df.columns=["Drug","Mild","Moderate","Severe","Life-Threatening"]
sig_df["Total"]=sig_df[["Mild","Moderate","Severe","Life-Threatening"]].sum(axis=1)
sig_df["Risk Score"]=((sig_df["Severe"]*3+sig_df["Life-Threatening"]*4)/sig_df["Total"]*10).round(1)
sig_df=sig_df.sort_values("Risk Score",ascending=False)

fig6=px.bar(sig_df,x="Drug",y=["Mild","Moderate","Severe","Life-Threatening"],barmode="stack",
            color_discrete_map=SEVER_COLOR)
fig6.update_layout(paper_bgcolor=t["PLOT_P"],plot_bgcolor=t["PLOT_B"],font_color=t["TEXT_S"],
                   xaxis=dict(gridcolor=t["GRID"]),yaxis=dict(gridcolor=t["GRID"],title="ADE Count"),
                   legend=dict(bgcolor="rgba(0,0,0,0.2)"),margin=dict(t=5,b=5),height=300)
st.plotly_chart(fig6,use_container_width=True)

cols_sig=st.columns(len(sig_df))
for col,(_,row) in zip(cols_sig,sig_df.iterrows()):
    score=row["Risk Score"]
    color="#ef4444" if score>3 else "#f59e0b" if score>1.5 else "#10b981"
    with col:
        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {color};border-radius:10px;padding:10px 6px;text-align:center"><div style="font-size:.72rem;font-weight:700;color:{t["TEXT"]};margin-bottom:4px">{row["Drug"].split()[0]}</div><div style="font-size:1.3rem;font-weight:800;color:{color};font-family:monospace">{score}</div><div style="font-size:.62rem;color:{t["TEXT_S"]}">Risk Score</div></div>',unsafe_allow_html=True)

st.markdown("---")
st.markdown(f'<div style="text-align:center;color:{t["TEXT_M"]};font-size:.75rem;padding:8px">ADEGuard v2.0 · CureviaAI · Built by Peter Pandey · Powered by BioBERT · HDBSCAN · SHAP/LIME</div>',unsafe_allow_html=True)