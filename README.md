<div align="center">

# 🛡️ ADEGuard
### AI-Powered Adverse Drug Event Detection & Classification System

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![BioBERT](https://img.shields.io/badge/BioBERT-NER-8B5CF6?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co)
[![HDBSCAN](https://img.shields.io/badge/HDBSCAN-Clustering-06B6D4?style=for-the-badge)](https://hdbscan.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

**Built for CureviaAI · Codebasics Resume Project Challenge**

[🚀 Live Demo](#) · [📹 Video Presentation](#) · [📄 Report](#) · [🔗 LinkedIn Post](#)

</div>

---

## 📌 Problem Statement

Since the COVID-19 pandemic outbreak in 2020, the world witnessed unprecedented mass vaccinations. With this, **Adverse Drug Events (ADEs)** — ranging from mild reactions to life-threatening complications — rose significantly. These are captured in the **VAERS (Vaccine Adverse Event Reporting System)** maintained by CDC and FDA.

**The Challenge:**
- Structured VAERS entries miss context (duration, intensity, severity)
- Free-text notes are rich but noisy and unstructured
- No standardized severity classification or age-specific patterns
- Regulators, hospitals, and pharma companies lack real-time actionable insights

**ADEGuard** bridges this gap with an end-to-end AI pipeline.

---

## 🎯 Solution Overview

```
Raw VAERS Narratives
        │
        ▼
┌──────────────────┐    ┌──────────────────┐
│  Gold Annotation │    │  Weak Supervision │
│  (12 samples)    │    │  (rule labels)    │
└────────┬─────────┘    └────────┬──────────┘
         │                       │
         └──────────┬────────────┘
                    ▼
         ┌──────────────────┐
         │   BioBERT NER    │  ← ADE + DRUG span extraction
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │ HDBSCAN Clustering│  ← Modifier-aware + Age-specific
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │ Severity Ensemble │  ← Rules + Weak Sup + BioBERT
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │  SHAP / LIME XAI │  ← Token highlights + explanations
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │ Streamlit Dashboard│ ← Multi-page interactive UI
         └──────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔬 **BioBERT NER** | Extracts ADE and DRUG entities with token-level highlighting |
| 🔵 **HDBSCAN Clustering** | Groups symptom variants by modifier (mild/moderate/severe) and age group |
| ⚖️ **Severity Ensemble** | Rule-based + Weak Supervision + optional BioBERT classifier |
| 💡 **XAI (SHAP/LIME)** | Feature importance, token highlights, decision reasoning |
| 📊 **Analytics Dashboard** | Trend analysis, heatmaps, drug safety signals, radar charts |
| 📄 **Report Export** | Download CSV/JSON reports for any batch of narratives |
| 🎨 **Dark/Light Theme** | Full theme toggle across all pages |
| ⚡ **Quick Analyze** | Instant analysis directly from the home page |

---

## 🗂️ Project Structure

```
ADEGuard/
├── app.py                        ← Main Streamlit app (Home + Quick Analyze)
├── requirements.txt              ← All dependencies
├── README.md                     ← This file
├── .gitignore                    ← Git ignore rules
├── LICENSE                       ← MIT License
│
├── pages/
│   ├── 1_NER.py                  ← NER Analysis (single + batch)
│   ├── 2_Clustering.py           ← HDBSCAN + SBERT clustering
│   ├── 3_Severity.py             ← Ensemble severity classification
│   ├── 4_Explainability.py       ← SHAP, LIME, token highlights
│   ├── 5_Dashboard.py            ← Full analytics dashboard
│   └── 6_Report.py               ← Batch report export (CSV/JSON)
│
├── utils/
│   ├── theme.py                  ← Shared dark/light theme system
│   ├── ner_module.py             ← BioBERT + rule-based NER
│   ├── clustering.py             ← HDBSCAN + Sentence-BERT
│   ├── severity.py               ← Ensemble severity classification
│   ├── explainability.py         ← SHAP, LIME, feature importance
│   └── data_utils.py             ← Data loading & preprocessing
│
└── data/
    ├── gold_data.py              ← Gold annotation generator
    ├── gold_annotations.json     ← 12 manually annotated narratives
    └── synthetic_narratives.csv  ← 200 synthetic VAERS-style reports
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9, 3.10, or 3.11
- pip

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ADEGuard.git
cd ADEGuard

# 2. Create virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate data (first time only)
cd data
python gold_data.py
cd ..

# 5. Launch the app
streamlit run app.py
```

App opens at **http://localhost:8501** 🎉

---

## 🔧 Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **NER** | BioBERT / Rule-based lexicon | ADE + DRUG entity extraction |
| **Embeddings** | Sentence-BERT (`all-MiniLM-L6-v2`) | Semantic text representation |
| **Clustering** | HDBSCAN + UMAP/t-SNE | Symptom variant grouping |
| **Classification** | Rules + Weak Supervision + Transformer | Severity labeling |
| **Explainability** | SHAP + LIME + Token highlights | Model interpretability |
| **UI** | Streamlit (multi-page) | Interactive dashboard |
| **Visualization** | Plotly | Charts, heatmaps, radar |
| **Data** | Gold annotations + Synthetic VAERS | Training + demo data |

---

## 📊 App Pages

| Page | Description |
|------|-------------|
| 🏠 **Home** | KPIs, trends, drug signals, quick analyze |
| 🔬 **NER Analysis** | Entity extraction with token highlighting |
| 🔵 **Clustering** | Age/modifier-aware symptom clustering |
| ⚖️ **Severity** | Ensemble classification with confidence |
| 💡 **Explainability** | SHAP, LIME, feature importance |
| 📊 **Dashboard** | Full analytics with filters |
| 📄 **Report Export** | Download CSV/JSON reports |

---

## 🧪 Quick Test (no UI)

```bash
python utils/ner_module.py
python utils/severity.py
python utils/clustering.py
python utils/explainability.py
```

---

## 📈 Sample Results

**Input:**
```
72-year-old male received Moderna mRNA-1273 vaccine. Within 15 minutes 
developed anaphylaxis with hypotension and respiratory distress. 
Administered epinephrine. Admitted to ICU.
```

**Output:**
- **DRUG**: Moderna mRNA-1273, epinephrine
- **ADE**: anaphylaxis, hypotension, respiratory distress
- **Age Group**: Elderly (72)
- **Severity**: 🔴 **Life-Threatening** (confidence: 93%)
- **Reasoning**: Critical care indicators detected (ICU), Severe biomedical event (anaphylaxis), Vulnerable age group (72 years)

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit: `git commit -m "Add your feature"`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Peter Pandey** — AI Engineer, CureviaAI  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/yourusername)

---

<div align="center">
Built with ❤️ for the <strong>Codebasics Resume Project Challenge</strong><br>
<em>"You're not just building a model. You're building a system that empowers doctors, supports regulators, and ultimately protects lives."</em>
</div>
