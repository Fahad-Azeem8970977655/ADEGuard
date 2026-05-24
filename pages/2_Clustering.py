import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Clustering · ADEGuard", page_icon="🔵", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.data_utils import load_all_data, AGE_GROUPS, MODIFIERS
from utils.clustering import cluster_ades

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

st.markdown("# 🔵 ADE Symptom Clustering")
st.markdown("Modifier-aware & age-specific clustering using HDBSCAN + Sentence-BERT.")

@st.cache_data
def load(): return load_all_data()
df = load()

st.markdown(f'<p class="section-header">Clustering Controls</p>', unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns(4)
with c1: method    = st.selectbox("Method", ["auto","hdbscan","kmeans"])
with c2: n_clusters = st.slider("K (KMeans)", 3, 12, 6)
with c3: filter_age = st.selectbox("Age Group", ["All"]+AGE_GROUPS)
with c4: filter_mod = st.selectbox("Modifier",  ["All"]+MODIFIERS)

if st.button("⚡ Run Clustering", type="primary", use_container_width=True):
    if df.empty:
        st.warning("No data loaded.")
    else:
        texts      = df.get("text", pd.Series()).str[:300].tolist()
        age_groups = df.get("age_group", pd.Series(["Unknown"]*len(texts))).tolist()
        sev_map    = {"Mild":"mild","Moderate":"moderate","Severe":"severe","Life-Threatening":"severe"}
        modifiers  = [sev_map.get(s,"unspecified") for s in df.get("severity", pd.Series(["Mild"]*len(texts)))]

        with st.spinner("Computing embeddings and clustering..."):
            try:
                result, cdf = cluster_ades(texts, age_groups, modifiers, method=method, n_clusters=n_clusters,
                                           filter_age_group=filter_age if filter_age!="All" else None,
                                           filter_modifier=filter_mod if filter_mod!="All" else None)
            except Exception as e:
                st.error(f"Clustering error: {e}"); st.stop()

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Points", len(cdf))
        m2.metric("Clusters", result.n_clusters)
        m3.metric("Noise", f"{result.noise_ratio:.1%}")
        m4.metric("Method", result.method.split("+")[0].upper())

        if "emb_x" in cdf.columns:
            cdf["cluster_str"] = cdf["cluster"].astype(str)
            cdf["preview"]     = cdf["text"].str[:80]+"..."
            fig = px.scatter(cdf, x="emb_x", y="emb_y", color="cluster_str",
                             hover_data={"preview":True,"age_group":True,"cluster_name":True,"emb_x":False,"emb_y":False},
                             color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_traces(marker=dict(size=7, opacity=0.8))
            fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                              xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]),
                              legend=dict(bgcolor="rgba(0,0,0,0.2)"), height=500)
            st.plotly_chart(fig, use_container_width=True)

        rows = [{"Cluster": cid, "Name": cname, "Size": len(cdf[cdf["cluster"]==cid])} for cid, cname in result.cluster_names.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("👆 Configure parameters above and click **Run Clustering**.")
    np.random.seed(42); n=100
    x  = np.concatenate([np.random.normal(i*3,0.8,n//5) for i in range(5)])
    y  = np.concatenate([np.random.normal(i*2,0.8,n//5) for i in range(5)])
    lb = np.repeat(["Anaphylaxis","Neurological","Injection Site","Cardiac","GI Events"], n//5)
    fig = px.scatter(x=x, y=y, color=lb, color_discrete_sequence=px.colors.qualitative.Bold, title="Example clusters (placeholder)")
    fig.update_traces(marker=dict(size=7,opacity=0.75))
    fig.update_layout(paper_bgcolor=t["PLOT_P"], plot_bgcolor=t["PLOT_B"], font_color=t["TEXT_S"],
                      xaxis=dict(gridcolor=t["GRID"]), yaxis=dict(gridcolor=t["GRID"]),
                      legend=dict(bgcolor="rgba(0,0,0,0.2)"), height=450)
    st.plotly_chart(fig, use_container_width=True)
