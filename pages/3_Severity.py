import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Severity · ADEGuard", page_icon="⚖️", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.severity import ensemble_classify, SEVERITY_LEVELS
from utils.data_utils import DEMO_NARRATIVES, load_all_data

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

st.markdown("# ⚖️ Severity Classification")
SEVER_COLOR = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}
BOX_BG      = {"Mild":"#064e3b","Moderate":"#451a03","Severe":"#450a0a","Life-Threatening":"#2e1065"}
BOX_BR      = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}

tab1, tab2, tab3 = st.tabs(["🔍 Single Text","📋 Batch","📊 Stats"])

with tab1:
    col_in, col_demo = st.columns([2,1])
    with col_in:
        user_text = st.text_area("Clinical narrative:", value=DEMO_NARRATIVES[1]["text"], height=140)
        user_age  = st.number_input("Patient Age", min_value=0, max_value=120, value=DEMO_NARRATIVES[1]["age"])
    with col_demo:
        st.markdown("**Quick Examples:**")
        for demo in DEMO_NARRATIVES:
            if st.button(demo["label"], key=f"sev_{demo['label'][:15]}", use_container_width=True):
                user_text = demo["text"]; user_age = demo["age"]; st.rerun()

    if st.button("⚖️ Classify Severity", type="primary", use_container_width=True):
        result = ensemble_classify(user_text, age=user_age if user_age>0 else -1)
        emoji  = {"Mild":"🟢","Moderate":"🟡","Severe":"🔴","Life-Threatening":"🚨"}.get(result.severity,"")
        color  = SEVER_COLOR.get(result.severity,"#94a3b8")
        bbg    = BOX_BG.get(result.severity,"#111")
        bbr    = BOX_BR.get(result.severity,"#555")
        st.markdown(f'<div style="background:{bbg};border:2px solid {bbr};border-radius:12px;padding:20px;text-align:center;margin:12px 0"><div style="font-size:1.8rem;font-weight:700;color:{color}">{emoji} {result.severity}</div><div style="color:{t["TEXT_S"]};font-size:.9rem">Confidence: {result.confidence:.0%}</div></div>', unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        c1.metric("Rule-Based",     result.rule_label)
        c2.metric("Weak Supervision",result.weak_label)
        c3.metric("Age-Adjusted",   "Yes ⚠️" if result.age_adjusted else "No")
        if result.matched_keywords:
            chips = " ".join(f'<span style="background:{t["BG_CARD"]};border:1px solid {SEVER_COLOR.get({1:"Mild",2:"Moderate",3:"Severe",4:"Life-Threatening"}.get(w,"Mild"),"#555")};color:{SEVER_COLOR.get({1:"Mild",2:"Moderate",3:"Severe",4:"Life-Threatening"}.get(w,"Mild"),"#555")};border-radius:6px;padding:2px 10px;font-size:.8rem">{kw}</span>' for kw, w in result.matched_keywords.items())
            st.markdown(chips, unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=result.confidence*100,
            number={"suffix":"%","font":{"size":28,"color":color}},
            gauge={"axis":{"range":[0,100]},"bar":{"color":color},"steps":[{"range":[0,40],"color":t["BG_CARD"]},{"range":[40,70],"color":t["BG_CARD"]},{"range":[70,100],"color":t["BG_CARD"]}]},
            title={"text":f"Confidence — {result.severity}","font":{"color":t["TEXT_S"],"size":14}}))
        fig.update_layout(paper_bgcolor=t["PLOT_P"], font_color=t["TEXT_S"], height=240, margin=dict(t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    batch = st.text_area("One narrative per line:", "\n".join([d["text"] for d in DEMO_NARRATIVES]), height=200)
    if st.button("⚡ Classify All", type="primary"):
        lines = [l.strip() for l in batch.strip().split("\n") if l.strip()]
        rows  = [{"#":i+1,"Preview":line[:80]+"...","Severity":r.severity,"Confidence":f"{r.confidence:.0%}","Rule":r.rule_label,"Weak":r.weak_label,"Age-Adj":"✓" if r.age_adjusted else ""}
                 for i, (line, r) in enumerate((line, ensemble_classify(line)) for line in lines)]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        sc = pd.Series([r["Severity"] for r in rows]).value_counts().reset_index()
        sc.columns = ["Severity","Count"]
        fig = px.bar(sc, x="Severity", y="Count", color="Severity", color_discrete_map=SEVER_COLOR)
        fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                          xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    try:
        df = load_all_data()
        if not df.empty and "severity" in df.columns:
            ca,cb = st.columns(2)
            with ca:
                sev_age = pd.crosstab(df["age_group"], df["severity"])
                for c in SEVERITY_LEVELS:
                    if c not in sev_age.columns: sev_age[c] = 0
                fig = px.bar(sev_age[SEVERITY_LEVELS].reset_index(), x="age_group", y=SEVERITY_LEVELS,
                             color_discrete_map=SEVER_COLOR, barmode="stack")
                fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                                  xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]))
                st.plotly_chart(fig, use_container_width=True)
            with cb:
                sc = df["severity"].value_counts().reset_index(); sc.columns = ["Severity","Count"]
                fig2 = px.pie(sc, names="Severity", values="Count", color="Severity",
                              color_discrete_map=SEVER_COLOR, hole=0.5)
                fig2.update_layout(paper_bgcolor=t["PLOT_P"], font_color=t["TEXT_S"])
                st.plotly_chart(fig2, use_container_width=True)
    except Exception as e:
        st.error(f"Error: {e}")
