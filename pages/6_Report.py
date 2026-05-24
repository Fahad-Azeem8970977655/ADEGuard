"""Report Export Page — ADEGuard"""
import streamlit as st
import pandas as pd
import json
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Report Export · ADEGuard", page_icon="📄", layout="wide")

from utils.theme import apply_theme, theme_sidebar, nav_sidebar
from utils.ner_module import extract_entities
from utils.severity import ensemble_classify
from utils.explainability import get_explanation_summary
from utils.data_utils import DEMO_NARRATIVES, load_all_data

t = apply_theme()
SEVER_COLOR = {"Mild":"#10b981","Moderate":"#f59e0b","Severe":"#ef4444","Life-Threatening":"#8b5cf6"}

with st.sidebar:
    st.markdown(f"<h2 style='color:{t['TEAL']}'>🛡️ ADEGuard</h2>",unsafe_allow_html=True)
    st.markdown("---")
    theme_sidebar(t)
    st.markdown("---")
    nav_sidebar(t)

st.markdown("# 📄 Report Export")
st.markdown("Generate downloadable analysis reports in CSV and JSON formats.")

tab1, tab2 = st.tabs(["📋 Batch Report Generator", "📊 Dataset Export"])

with tab1:
    st.markdown(f'<p class="section-header">Batch Analysis & Export</p>',unsafe_allow_html=True)
    st.markdown(f'<div class="info-box">Enter multiple narratives below. ADEGuard will run full NER + Severity analysis and generate a downloadable CSV report.</div>',unsafe_allow_html=True)

    default_texts = "\n".join([d["text"] for d in DEMO_NARRATIVES])
    batch_input = st.text_area("Enter narratives (one per line):", value=default_texts, height=220)
    
    col1, col2 = st.columns(2)
    with col1:
        include_ner      = st.checkbox("Include NER entities", value=True)
        include_severity = st.checkbox("Include severity classification", value=True)
    with col2:
        include_explain  = st.checkbox("Include explanation reasoning", value=True)
        include_keywords = st.checkbox("Include matched keywords", value=True)

    if st.button("⚡ Generate Report", type="primary", use_container_width=True):
        lines = [l.strip() for l in batch_input.strip().split("\n") if l.strip()]
        if not lines:
            st.warning("Please enter at least one narrative.")
        else:
            rows = []
            progress = st.progress(0, text="Analyzing narratives...")
            for i, line in enumerate(lines):
                progress.progress((i+1)/len(lines), text=f"Processing {i+1}/{len(lines)}...")
                ner = extract_entities(line)
                sev = ensemble_classify(line, age=ner.age)
                exp = get_explanation_summary(line, sev.severity, ner.age)

                row = {
                    "ID": f"RPT{i+1:04d}",
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Narrative": line[:200],
                    "Age": ner.age if ner.age >= 0 else "Unknown",
                    "Age Group": ner.age_group,
                }
                if include_ner:
                    row["ADE Entities"] = " | ".join([e.text for e in ner.entities if e.label=="ADE"]) or "None"
                    row["DRUG Entities"] = " | ".join([e.text for e in ner.entities if e.label=="DRUG"]) or "None"
                    row["Total Entities"] = len(ner.entities)
                if include_severity:
                    row["Severity"] = sev.severity
                    row["Confidence"] = f"{sev.confidence:.0%}"
                    row["Rule Label"] = sev.rule_label
                    row["Weak Label"] = sev.weak_label
                    row["Age Adjusted"] = "Yes" if sev.age_adjusted else "No"
                if include_explain:
                    row["Reasoning"] = " | ".join(exp.get("reasons",[]))
                if include_keywords:
                    row["Keywords"] = ", ".join(list(sev.matched_keywords.keys())[:5])
                rows.append(row)

            progress.empty()
            report_df = pd.DataFrame(rows)
            st.success(f"✅ Report generated for {len(report_df)} narratives!")

            # Preview
            st.dataframe(report_df, use_container_width=True, height=300, hide_index=True)

            # Summary stats
            st.markdown(f'<p class="section-header">Summary</p>',unsafe_allow_html=True)
            sc1,sc2,sc3,sc4 = st.columns(4)
            sc1.metric("Total Analyzed", len(report_df))
            if "Severity" in report_df.columns:
                sc2.metric("Severe+Critical", len(report_df[report_df["Severity"].isin(["Severe","Life-Threatening"])]))
                sc3.metric("Mild", len(report_df[report_df["Severity"]=="Mild"]))
                sc4.metric("Moderate", len(report_df[report_df["Severity"]=="Moderate"]))

            # Downloads
            st.markdown(f'<p class="section-header">Download</p>',unsafe_allow_html=True)
            dl1, dl2 = st.columns(2)
            with dl1:
                csv_data = report_df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download CSV Report", data=csv_data,
                                   file_name=f"ADEGuard_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                                   mime="text/csv", use_container_width=True)
            with dl2:
                json_data = report_df.to_json(orient="records", indent=2).encode("utf-8")
                st.download_button("⬇️ Download JSON Report", data=json_data,
                                   file_name=f"ADEGuard_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                                   mime="application/json", use_container_width=True)

with tab2:
    st.markdown(f'<p class="section-header">Dataset Export</p>',unsafe_allow_html=True)
    try:
        df = load_all_data()
        if not df.empty:
            st.markdown(f'<div class="info-box">📦 {len(df)} records loaded. Filter and export below.</div>',unsafe_allow_html=True)
            
            f1,f2 = st.columns(2)
            with f1:
                sev_filter = st.multiselect("Filter Severity", ["Mild","Moderate","Severe","Life-Threatening"], default=["Mild","Moderate","Severe","Life-Threatening"])
            with f2:
                ag_filter  = st.multiselect("Filter Age Group", ["Infant","Pediatric","Adolescent","Young Adult","Adult","Elderly"], default=["Infant","Pediatric","Adolescent","Young Adult","Adult","Elderly"])

            filtered = df[df["severity"].isin(sev_filter) & df["age_group"].isin(ag_filter)] if sev_filter and ag_filter else df
            st.dataframe(filtered, use_container_width=True, height=320, hide_index=True)
            st.caption(f"Showing {len(filtered)} of {len(df)} records")

            d1,d2 = st.columns(2)
            with d1:
                st.download_button("⬇️ Download Filtered CSV", data=filtered.to_csv(index=False).encode("utf-8"),
                                   file_name="ADEGuard_Dataset.csv", mime="text/csv", use_container_width=True)
            with d2:
                st.download_button("⬇️ Download Gold Annotations JSON",
                                   data=open("data/gold_annotations.json","rb").read(),
                                   file_name="gold_annotations.json", mime="application/json", use_container_width=True)
    except Exception as e:
        st.error(f"Error loading data: {e}")
