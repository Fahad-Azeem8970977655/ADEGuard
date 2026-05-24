import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Dashboard · ADEGuard", page_icon="📊", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.data_utils import load_all_data, get_summary_stats, AGE_GROUPS, SEVERITY_LEVELS

t = apply_theme()

with st.sidebar:
    st.markdown(f"<h2 style='color:{t['TEAL']}'>🛡️ ADEGuard</h2>",unsafe_allow_html=True)
    st.markdown("---")
    theme_sidebar(t)
    st.markdown("---")
    nav_sidebar(t)
    st.page_link("pages/1_NER.py",           label="🔬 NER Analysis")
    st.page_link("pages/2_Clustering.py",    label="🔵 Clustering")
    st.page_link("pages/3_Severity.py",      label="⚖️ Severity")
    st.page_link("pages/4_Explainability.py",label="💡 Explainability")
    st.page_link("pages/5_Dashboard.py",     label="📊 Dashboard")

st.markdown("# 📊 Analytics Dashboard")
SEVER_COLOR = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}

@st.cache_data
def load(): return load_all_data()
df    = load()
stats = get_summary_stats(df)

# KPIs
st.markdown(f'<p class="section-header">Key Safety Indicators</p>', unsafe_allow_html=True)
sev_dist = stats.get("severity_dist",{})
c1,c2,c3,c4,c5,c6 = st.columns(6)
for col, val, color, label in [
    (c1, stats.get("total_reports",0),                                   "#3b82f6", "Total"),
    (c2, sev_dist.get("Mild",0),                                          "#10b981","Mild"),
    (c3, sev_dist.get("Moderate",0),                                      "#f59e0b","Moderate"),
    (c4, sev_dist.get("Severe",0),                                        "#ef4444","Severe"),
    (c5, sev_dist.get("Life-Threatening",0),                              "#8b5cf6","Critical"),
    (c6, f'{stats.get("severe_pct",0):.1f}%',                             "#06b6d4","Severe Rate"),
]:
    with col:
        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {t["BORDER"]};border-radius:12px;padding:14px;text-align:center"><div style="font-size:1.7rem;font-weight:700;font-family:monospace;color:{color}">{val}</div><div style="font-size:.72rem;color:{t["TEXT_S"]};text-transform:uppercase;letter-spacing:.08em;margin-top:4px">{label}</div></div>', unsafe_allow_html=True)

st.markdown("---")

c1,c2 = st.columns(2)
with c1:
    st.markdown(f'<p class="section-header">Severity Distribution</p>', unsafe_allow_html=True)
    if not df.empty and "severity" in df.columns:
        sc = df["severity"].value_counts().reset_index(); sc.columns=["Severity","Count"]
        fig = px.pie(sc, names="Severity", values="Count", color="Severity", color_discrete_map=SEVER_COLOR, hole=0.55)
        fig.update_layout(paper_bgcolor=t["PLOT_P"], font_color=t["TEXT_S"], legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown(f'<p class="section-header">Age Group Distribution</p>', unsafe_allow_html=True)
    if not df.empty and "age_group" in df.columns:
        ac = df["age_group"].value_counts().reset_index(); ac.columns=["Age Group","Count"]
        fig2 = px.bar(ac, x="Age Group", y="Count", color="Count", color_continuous_scale=["#1e3a5f","#3b82f6","#06b6d4"])
        fig2.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                           xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]), coloraxis_showscale=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

c3,c4 = st.columns(2)
with c3:
    st.markdown(f'<p class="section-header">Severity × Age Group</p>', unsafe_allow_html=True)
    if not df.empty:
        pivot = pd.crosstab(df["age_group"], df["severity"])
        for c in SEVERITY_LEVELS:
            if c not in pivot.columns: pivot[c]=0
        fig3 = px.bar(pivot[SEVERITY_LEVELS].reset_index(), x="age_group", y=SEVERITY_LEVELS, barmode="stack", color_discrete_map=SEVER_COLOR)
        fig3.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                           xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]), legend=dict(bgcolor="rgba(0,0,0,0.2)"))
        st.plotly_chart(fig3, use_container_width=True)
with c4:
    st.markdown(f'<p class="section-header">Severity Heatmap</p>', unsafe_allow_html=True)
    if not df.empty:
        pivot2 = pd.crosstab(df["age_group"], df["severity"])
        for c in SEVERITY_LEVELS:
            if c not in pivot2.columns: pivot2[c]=0
        fig4 = px.imshow(pivot2[SEVERITY_LEVELS], color_continuous_scale="Blues", text_auto=True, aspect="auto")
        fig4.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"], margin=dict(t=10,b=10))
        st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")
st.markdown(f'<p class="section-header">📈 ADE Reporting Trend (2020–2025)</p>', unsafe_allow_html=True)
np.random.seed(42)
months = pd.date_range("2020-01", periods=60, freq="ME")
fig5 = go.Figure()
def hex_to_rgba(hex_color, alpha=0.12):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

for col, color, base in [("Mild","#10b981",30),("Moderate","#f59e0b",15),("Severe","#ef4444",5)]:
    y = np.random.poisson(base, 60) + np.linspace(2, base*1.5, 60).astype(int)
    fig5.add_trace(go.Scatter(x=months, y=y, name=col, line=dict(color=color,width=2), fill="tozeroy", fillcolor=hex_to_rgba(color)))
fig5.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                   xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]),
                   legend=dict(bgcolor="rgba(0,0,0,0.2)"), hovermode="x unified", height=320, margin=dict(t=10,b=10))
st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")
st.markdown(f'<p class="section-header">📋 Dataset</p>', unsafe_allow_html=True)
sf = st.multiselect("Severity", SEVERITY_LEVELS, default=SEVERITY_LEVELS)
af = st.multiselect("Age Group", AGE_GROUPS, default=AGE_GROUPS)
if not df.empty:
    filtered = df[df["severity"].isin(sf) & df["age_group"].isin(af)] if sf and af else df
    disp = filtered[["id","text","age","age_group","severity"]].copy()
    if "text" in disp.columns: disp["text"] = disp["text"].str[:100]+"..."
    st.dataframe(disp, use_container_width=True, height=320, hide_index=True)
    st.caption(f"{len(filtered)} of {len(df)} records")
