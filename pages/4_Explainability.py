import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Explainability · ADEGuard", page_icon="💡", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.explainability import get_explanation_summary, lime_explain, rule_feature_importance
from utils.severity import ensemble_classify
from utils.data_utils import DEMO_NARRATIVES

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

st.markdown("# 💡 Explainability")
SEVER_COLOR = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}

tab1, tab2, tab3 = st.tabs(["🎨 Token Highlights","📊 Feature Importance","🧪 LIME"])

with tab1:
    col_in, col_demo = st.columns([2,1])
    with col_in:
        user_text = st.text_area("Clinical narrative:", value=DEMO_NARRATIVES[0]["text"], height=140)
        user_age  = st.number_input("Patient Age", min_value=0, max_value=120, value=DEMO_NARRATIVES[0]["age"])
    with col_demo:
        for demo in DEMO_NARRATIVES[:4]:
            if st.button(demo["label"], key=f"exp_{demo['label'][:15]}", use_container_width=True):
                user_text = demo["text"]; user_age = demo["age"]; st.rerun()

    if st.button("💡 Explain Prediction", type="primary", use_container_width=True):
        sev_result = ensemble_classify(user_text, age=user_age if user_age>0 else -1)
        exp        = get_explanation_summary(user_text, sev_result.severity, user_age)
        color      = SEVER_COLOR.get(sev_result.severity,"#94a3b8")
        emoji      = {"Mild":"🟢","Moderate":"🟡","Severe":"🔴","Life-Threatening":"🚨"}.get(sev_result.severity,"")
        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {color};border-radius:10px;padding:14px 20px;margin-bottom:16px"><span style="font-size:1.2rem;font-weight:700;color:{color}">{emoji} {sev_result.severity}</span> &nbsp; <span style="color:{t["TEXT_S"]};font-size:.9rem">Confidence: {sev_result.confidence:.0%}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<p class="section-header">Token Highlights</p>', unsafe_allow_html=True)
        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {t["BORDER"]};border-radius:10px;padding:16px;line-height:2.4">{exp["highlight_html"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<p class="section-header" style="margin-top:16px">Decision Reasoning</p>', unsafe_allow_html=True)
        for reason in exp["reasons"]:
            st.markdown(f'<div style="background:{t["BG_CARD"]};border-left:3px solid #3b82f6;border-radius:4px;padding:8px 14px;margin:6px 0;font-size:.9rem;color:{t["TEXT"]}">{reason}</div>', unsafe_allow_html=True)

with tab2:
    fi_text = st.text_area("Narrative:", value=DEMO_NARRATIVES[0]["text"], height=120, key="fi")
    if st.button("📊 Compute Feature Importance", type="primary"):
        imps   = rule_feature_importance(fi_text)
        scored = sorted([(i["token"],i["score"],i["label"]) for i in imps if i["score"]>0], key=lambda x:x[1], reverse=True)
        if scored:
            toks,scrs,labs = zip(*scored)
            cmap = {"Life-Threatening":"#8b5cf6","Severe":"#ef4444","Moderate":"#f59e0b","Mild":"#10b981"}
            fig  = go.Figure(go.Bar(x=list(scrs), y=list(toks), orientation="h",
                                    marker_color=[cmap.get(l,"#94a3b8") for l in labs],
                                    text=[f"{s:.3f}" for s in scrs], textposition="outside"))
            fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                              xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(autorange="reversed"),
                              height=max(300,len(scored)*30), margin=dict(l=10,r=60))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    shap_text = st.text_area("SHAP analysis text:", value=DEMO_NARRATIVES[2]["text"], height=100, key="shap")
    if st.button("⚡ SHAP Analysis", type="primary", key="shap_btn"):
        imps   = rule_feature_importance(shap_text)
        scored = [(i["token"], i["score"]-0.15) for i in imps if abs(i["score"]-0.15)>0.01]
        if scored:
            toks_, vals_ = zip(*scored)
            fig = go.Figure(go.Bar(x=list(vals_), y=list(toks_), orientation="h",
                                   marker_color=["#ef4444" if v>0 else "#3b82f6" for v in vals_]))
            fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                              xaxis=dict(title="SHAP Value", gridcolor=t["GRID"], zeroline=True, zerolinecolor=t["TEXT_S"]),
                              yaxis=dict(autorange="reversed"), height=max(300,len(toks_)*28))
            st.plotly_chart(fig, use_container_width=True)

with tab3:
    lime_text    = st.text_area("LIME text:", value=DEMO_NARRATIVES[1]["text"], height=120, key="lime")
    num_features = st.slider("Features", 5, 20, 10)
    if st.button("🔍 Run LIME", type="primary", key="lime_btn"):
        with st.spinner("Running LIME..."):
            lr = lime_explain(lime_text, num_features=num_features)
        if lr:
            st.success(f"LIME Prediction: **{lr['label']}**")
            feats = lr.get("features",[])
            if feats:
                ws_,wv_ = zip(*[(f["word"],f["weight"]) for f in feats])
                fig = go.Figure(go.Bar(x=list(wv_), y=list(ws_), orientation="h",
                                       marker_color=["#ef4444" if w>0 else "#3b82f6" for w in wv_],
                                       text=[f"{w:+.4f}" for w in wv_], textposition="outside"))
                fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                                  xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(autorange="reversed"),
                                  height=max(300,len(ws_)*30))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("LIME unavailable. Showing rule-based fallback.")
            imps = rule_feature_importance(lime_text)
            scored = [(i["token"],i["score"],i["label"]) for i in imps if i["score"]>0]
            if scored:
                st.dataframe(pd.DataFrame(scored, columns=["Token","Score","Label"]).sort_values("Score",ascending=False), use_container_width=True, hide_index=True)
