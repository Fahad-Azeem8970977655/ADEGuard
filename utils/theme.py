"""Shared theme utility — ADEGuard"""
import streamlit as st

def apply_theme():
    if "theme" not in st.session_state:
        st.session_state.theme = "dark"
    is_dark = st.session_state.theme == "dark"
    if is_dark:
        BG         = "#0a0e1a"
        BG_SB      = "linear-gradient(180deg,#0d1420 0%,#111827 100%)"
        BG_CARD    = "#111827"
        BG_CARD2   = "#1a2235"
        TEXT       = "#f1f5f9"
        TEXT_S     = "#94a3b8"
        TEXT_M     = "#475569"
        BORDER     = "#1e2d45"
        TEAL       = "#06b6d4"
        INPUT_BG   = "#111827"
        GRID       = "#1e2d45"
        PLOT_P     = "rgba(0,0,0,0)"
        PLOT_B     = "rgba(0,0,0,0)"
        TGL_BG     = "#1e3a5f"
        TGL_T      = "#93c5fd"
        TGL_ICON   = "☀️"
        TGL_LBL    = "Light Mode"
        BTN_BG     = "linear-gradient(135deg,#1d4ed8,#0284c7)"
        TAG_BG     = "#1e293b"
    else:
        BG         = "#f0f4f8"
        BG_SB      = "linear-gradient(180deg,#e2e8f0 0%,#f8fafc 100%)"
        BG_CARD    = "#ffffff"
        BG_CARD2   = "#f1f5f9"
        TEXT       = "#0f172a"
        TEXT_S     = "#475569"
        TEXT_M     = "#94a3b8"
        BORDER     = "#cbd5e1"
        TEAL       = "#0891b2"
        INPUT_BG   = "#ffffff"
        GRID       = "#e2e8f0"
        PLOT_P     = "rgba(255,255,255,0)"
        PLOT_B     = "rgba(248,250,252,0.9)"
        TGL_BG     = "#1e293b"
        TGL_T      = "#f8fafc"
        TGL_ICON   = "🌙"
        TGL_LBL    = "Dark Mode"
        BTN_BG     = "linear-gradient(135deg,#1d4ed8,#0284c7)"
        TAG_BG     = "#e2e8f0"

    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');
html,body,[class*="css"],.stApp {font-family:'Space Grotesk',sans-serif!important;background-color:BG_VAL!important;color:TEXT_VAL!important;}
.stApp,.main,.main .block-container {background-color:BG_VAL!important;color:TEXT_VAL!important;}
section[data-testid="stSidebar"] {background:BG_SB_VAL!important;border-right:1px solid BORDER_VAL!important;}
section[data-testid="stSidebar"] * {color:TEXT_VAL!important;}
p,span,div,h1,h2,h3,h4,h5,h6,li {color:TEXT_VAL!important;}
.section-header {font-size:1.05rem;font-weight:700;color:TEAL_VAL!important;border-bottom:2px solid BORDER_VAL;padding-bottom:8px;margin:20px 0 14px 0;text-transform:uppercase;letter-spacing:.06em;}
.stButton>button {background:BTN_BG_VAL!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;transition:all 0.2s!important;}
.stButton>button:hover {transform:translateY(-1px)!important;box-shadow:0 4px 14px rgba(59,130,246,0.4)!important;}
.theme-toggle-btn>button {background:TGL_BG_VAL!important;color:TGL_T_VAL!important;border:1px solid BORDER_VAL!important;border-radius:20px!important;font-size:.83rem!important;width:100%!important;}
div[data-testid="stMetricValue"] {font-family:'JetBrains Mono',monospace!important;color:TEAL_VAL!important;}
div[data-testid="metric-container"] {background:BG_CARD_VAL!important;border:1px solid BORDER_VAL!important;border-radius:12px!important;padding:14px!important;}
div[data-testid="stMetricLabel"] span {color:TEXT_S_VAL!important;}
.stTextArea textarea,.stTextInput input,.stNumberInput input {background:INPUT_BG_VAL!important;color:TEXT_VAL!important;border:1px solid BORDER_VAL!important;border-radius:8px!important;}
.stSelectbox>div>div,.stMultiSelect>div>div {background:INPUT_BG_VAL!important;color:TEXT_VAL!important;border:1px solid BORDER_VAL!important;}
.stSelectbox label,.stTextArea label,.stSlider label,.stNumberInput label,.stMultiSelect label,.stRadio label {color:TEXT_S_VAL!important;font-size:.85rem!important;}
div[data-testid="stExpander"] {background:BG_CARD_VAL!important;border:1px solid BORDER_VAL!important;border-radius:10px!important;}
.stTabs [data-baseweb="tab-list"] {background:BG_CARD_VAL!important;border-radius:10px!important;border:1px solid BORDER_VAL!important;padding:4px!important;}
.stTabs [data-baseweb="tab"] {background:transparent!important;color:TEXT_S_VAL!important;border-radius:8px!important;font-weight:500!important;}
.stTabs [aria-selected="true"] {background:TEAL_VAL!important;color:white!important;}
.stTabs [data-baseweb="tab-panel"] {background:BG_VAL!important;padding-top:16px!important;}
hr {border-color:BORDER_VAL!important;margin:16px 0!important;}
.card {background:BG_CARD_VAL;border:1px solid BORDER_VAL;border-radius:14px;padding:20px;margin:8px 0;}
.card-hover {transition:all 0.2s;}
.info-box {background:BG_CARD2_VAL;border-left:4px solid #3b82f6;border-radius:8px;padding:12px 16px;margin:8px 0;color:TEXT_VAL!important;}
.tag {display:inline-block;background:TAG_BG_VAL;border:1px solid BORDER_VAL;border-radius:20px;padding:2px 12px;margin:2px;font-size:.78rem;font-weight:500;color:TEXT_S_VAL!important;}
</style>
"""
    css = css.replace("BG_VAL", BG)
    css = css.replace("BG_SB_VAL", BG_SB)
    css = css.replace("BG_CARD_VAL", BG_CARD)
    css = css.replace("BG_CARD2_VAL", BG_CARD2)
    css = css.replace("TEXT_VAL", TEXT)
    css = css.replace("TEXT_S_VAL", TEXT_S)
    css = css.replace("BORDER_VAL", BORDER)
    css = css.replace("TEAL_VAL", TEAL)
    css = css.replace("INPUT_BG_VAL", INPUT_BG)
    css = css.replace("TGL_BG_VAL", TGL_BG)
    css = css.replace("TGL_T_VAL", TGL_T)
    css = css.replace("BTN_BG_VAL", BTN_BG)
    css = css.replace("TAG_BG_VAL", TAG_BG)
    st.markdown(css, unsafe_allow_html=True)

    return dict(
        is_dark=is_dark, BG=BG, BG_CARD=BG_CARD, BG_CARD2=BG_CARD2,
        TEXT=TEXT, TEXT_S=TEXT_S, TEXT_M=TEXT_M, BORDER=BORDER,
        TEAL=TEAL, GRID=GRID, PLOT_P=PLOT_P, PLOT_B=PLOT_B,
        TGL_ICON=TGL_ICON, TGL_LBL=TGL_LBL, TGL_BG=TGL_BG, TGL_T=TGL_T,
        INPUT_BG=INPUT_BG, BTN_BG=BTN_BG, TAG_BG=TAG_BG
    )


def theme_sidebar(t):
    def toggle():
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

    label_html = "<p style='font-size:.78rem;font-weight:700;color:" + t['TEXT_S'] + ";text-transform:uppercase;letter-spacing:.1em;margin-bottom:6px'>🎨 Appearance</p>"
    st.markdown(label_html, unsafe_allow_html=True)
    st.markdown('<div class="theme-toggle-btn">', unsafe_allow_html=True)
    st.button(
        t['TGL_ICON'] + "  " + t['TGL_LBL'],
        on_click=toggle,
        key="theme_btn_page",
        use_container_width=True
    )
    st.markdown('</div>', unsafe_allow_html=True)
    mode = "🌑 Dark" if t["is_dark"] else "🌕 Light"
    mode_html = "<p style='font-size:.7rem;color:" + t['TEXT_M'] + ";margin-top:4px;margin-bottom:4px;text-align:center'>Active: " + mode + " Mode</p>"
    st.markdown(mode_html, unsafe_allow_html=True)


def nav_sidebar(t):
    nav_html = "<p style='font-size:.78rem;font-weight:700;color:" + t['TEXT_S'] + ";text-transform:uppercase;letter-spacing:.1em;margin-bottom:8px'>📌 Navigation</p>"
    st.markdown(nav_html, unsafe_allow_html=True)
    pages = [
        ("app.py",                    "🏠 Home"),
        ("pages/1_NER.py",            "🔬 NER Analysis"),
        ("pages/2_Clustering.py",     "🔵 Clustering"),
        ("pages/3_Severity.py",       "⚖️ Severity"),
        ("pages/4_Explainability.py", "💡 Explainability"),
        ("pages/5_Dashboard.py",      "📊 Dashboard"),
        ("pages/6_Report.py",         "📄 Report Export"),
    ]
    for path, label in pages:
        st.page_link(path, label=label)
