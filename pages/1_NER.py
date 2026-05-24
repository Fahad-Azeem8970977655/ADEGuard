import streamlit as st
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="NER Analysis · ADEGuard", page_icon="🔬", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.ner_module import extract_entities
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

st.markdown("# 🔬 NER Analysis")
st.markdown("Extract **ADE** and **DRUG** entities from clinical narratives.")

tab1, tab2, tab3 = st.tabs(["🔤 Single Narrative", "📋 Batch Analysis", "🏷️ Gold Annotations"])

with tab1:
    col_in, col_demo = st.columns([2,1])
    with col_in:
        st.markdown(f'<p class="section-header">Input Narrative</p>', unsafe_allow_html=True)
        user_text = st.text_area("Paste clinical narrative:", value=DEMO_NARRATIVES[0]["text"], height=140)
        user_age  = st.number_input("Patient Age", min_value=0, max_value=120, value=DEMO_NARRATIVES[0]["age"])
    with col_demo:
        st.markdown(f'<p class="section-header">Demo Examples</p>', unsafe_allow_html=True)
        for demo in DEMO_NARRATIVES:
            if st.button(demo["label"], key=f"demo_{demo['label'][:15]}", use_container_width=True):
                user_text = demo["text"]
                user_age  = demo["age"]
                st.rerun()

    if st.button("🔍 Extract Entities", type="primary", use_container_width=True):
        with st.spinner("Running NER..."):
            result = extract_entities(user_text, age=user_age if user_age > 0 else -1)

        st.markdown("---")
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("ADE Entities",  len([e for e in result.entities if e.label=="ADE"]))
        c2.metric("DRUG Entities", len([e for e in result.entities if e.label=="DRUG"]))
        c3.metric("Age Group",     result.age_group)
        c4.metric("Severity",      result.severity)
        c5.metric("Confidence",    f"{result.severity_confidence:.0%}")

        st.markdown(f'<p class="section-header">Token-Level Highlighting</p>', unsafe_allow_html=True)
        token_html = []
        for tok, lab in zip(result.tokens, result.token_labels):
            if lab.endswith("ADE"):
                token_html.append(f'<span style="background:#7f1d1d;color:#fca5a5;border-radius:4px;padding:2px 6px;margin:2px;display:inline-block">{tok}</span>')
            elif lab.endswith("DRUG"):
                token_html.append(f'<span style="background:#1e3a5f;color:#93c5fd;border-radius:4px;padding:2px 6px;margin:2px;display:inline-block">{tok}</span>')
            else:
                token_html.append(f'<span style="display:inline-block;padding:2px 4px;margin:2px;color:{t["TEXT"]}">{tok}</span>')

        st.markdown(f'<div style="background:{t["BG_CARD"]};border:1px solid {t["BORDER"]};border-radius:10px;padding:16px;line-height:2.4;font-size:1rem">{" ".join(token_html)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:6px;font-size:.78rem;color:{t["TEXT_S"]}"><span style="background:#7f1d1d;color:#fca5a5;border-radius:3px;padding:1px 6px">ADE</span> &nbsp; <span style="background:#1e3a5f;color:#93c5fd;border-radius:3px;padding:1px 6px">DRUG</span></div>', unsafe_allow_html=True)

        if result.entities:
            st.markdown(f'<p class="section-header" style="margin-top:20px">Extracted Entities</p>', unsafe_allow_html=True)
            ent_df = pd.DataFrame([{"Entity": e.text, "Type": e.label, "Modifier": e.modifier, "Confidence": f"{e.confidence:.0%}", "Span": f"{e.start}–{e.end}"} for e in result.entities])
            st.dataframe(ent_df, use_container_width=True, hide_index=True)

with tab2:
    st.markdown(f'<p class="section-header">Batch NER</p>', unsafe_allow_html=True)
    batch_input = st.text_area("One narrative per line:", value="\n".join([d["text"] for d in DEMO_NARRATIVES[:4]]), height=200)
    if st.button("⚡ Run Batch NER", type="primary"):
        lines = [l.strip() for l in batch_input.strip().split("\n") if l.strip()]
        rows = []
        with st.spinner(f"Processing {len(lines)} narratives..."):
            for i, line in enumerate(lines):
                r = extract_entities(line)
                rows.append({"#": i+1, "Preview": line[:80]+"...", "ADEs": "; ".join([e.text for e in r.entities if e.label=="ADE"]) or "—", "DRUGs": "; ".join([e.text for e in r.entities if e.label=="DRUG"]) or "—", "Severity": r.severity, "Conf": f"{r.severity_confidence:.0%}"})
        st.success(f"✅ {len(rows)} narratives processed")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab3:
    st.markdown(f'<p class="section-header">Gold-Annotated Samples</p>', unsafe_allow_html=True)
    try:
        from utils.data_utils import load_gold_annotations
        gold_df = load_gold_annotations()
        for _, row in gold_df.iterrows():
            with st.expander(f"[{row.get('severity','?')}] {row.get('id','?')} — Age {row.get('age','?')} ({row.get('age_group','?')})"):
                st.markdown(f"**Text:** {row.get('text','')}")
                ca, cb = st.columns(2)
                ca.markdown(f"**ADEs:** `{row.get('ades','—')}`")
                cb.markdown(f"**DRUGs:** `{row.get('drugs','—')}`")
    except Exception as e:
        st.error(f"Could not load gold data: {e}")
