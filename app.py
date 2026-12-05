# -*- coding: utf-8 -*-
"""
INTERFACE STREAMLIT (connectée aux modèles sauvegardés par Agricu.py)
Lancer depuis le dossier du projet :
    streamlit run app.py
"""
import os
import base64
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score

os.chdir(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(
    page_title="أرضي - Rendement et culture",
    page_icon="assets/logo.png" if os.path.exists("assets/logo.png") else "🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
        "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]


# ---------------------------------------------------------------------
# Design (repris de app - Copie.py)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --forest: #244B3A;
        --forest-deep: #18392D;
        --leaf: #5C8D68;
        --sage: #A9BE9A;
        --mint: #E7F0E5;
        --cream: #F7F6EF;
        --ink: #1F3128;
        --muted: #4E5E54;
        --line: #DCE2D4;
        --input-border: #C4D0BE;
        --terracotta: #C77D5B;
        --gold: #D6B56D;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink) !important;
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--cream) !important;
        color: var(--ink) !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
        color: var(--forest-deep) !important;
    }
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stHeader"] svg,
    [data-testid="stToolbar"] * {
        color: var(--forest-deep) !important;
        fill: currentColor;
    }

    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1450px; }

    h1, h2, h3, h4, h5, h6,
    [data-testid="stHeading"] *,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stMarkdownContainer"] h5,
    [data-testid="stMarkdownContainer"] h6 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--forest-deep) !important;
        letter-spacing: -0.02em;
    }
    h1 { font-weight: 800 !important; }
    h2, h3, h4, h5 { font-weight: 700 !important; }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] b,
    [data-testid="stText"] {
        color: var(--ink) !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E8EFE5 0%, #DCE8D8 100%) !important;
        border-right: 1px solid #C8D6C5 !important;
        color: var(--ink) !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 0.85rem; }
    [data-testid="stSidebarHeader"] { padding: 0.6rem 1rem 0 1rem !important; min-height: 2rem !important; }
    [data-testid="stSidebarUserContent"] { padding-top: 0.25rem !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h5 {
        color: var(--forest-deep) !important;
    }
    [data-testid="stSidebar"] hr { border-color: #C5D4C2 !important; }

    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stCheckbox"] label p {
        color: var(--forest-deep) !important;
        font-weight: 600 !important;
    }

    [data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 18px !important;
        padding: 22px 24px !important;
        box-shadow: 0 5px 18px rgba(38, 56, 47, 0.045);
    }

    [data-testid="stNumberInput"] div[data-baseweb="input"],
    [data-testid="stNumberInput"] div[data-baseweb="input"] > div,
    [data-testid="stNumberInput"] div[data-baseweb="base-input"],
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background-color: var(--cream) !important;
        border-color: var(--input-border) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }
    [data-testid="stNumberInput"] input,
    div[data-baseweb="input"] input {
        background-color: var(--cream) !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        font-weight: 500 !important;
    }
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"],
    [data-testid="stNumberInput"] button,
    div[data-baseweb="input"] button {
        background-color: var(--mint) !important;
        color: var(--forest-deep) !important;
        border-color: var(--input-border) !important;
    }
    [data-testid="stNumberInputStepDown"]:hover,
    [data-testid="stNumberInputStepUp"]:hover,
    [data-testid="stNumberInput"] button:hover,
    div[data-baseweb="input"] button:hover {
        background-color: #D5E4D1 !important;
        color: var(--forest-deep) !important;
    }
    [data-testid="stNumberInput"] button svg,
    div[data-baseweb="input"] button svg {
        fill: var(--forest-deep) !important;
        color: var(--forest-deep) !important;
    }

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div {
        background-color: var(--cream) !important;
        border-color: var(--input-border) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] div {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
    }
    div[data-baseweb="select"] svg {
        fill: var(--forest-deep) !important;
        color: var(--forest-deep) !important;
    }

    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"],
    [role="listbox"] {
        background-color: #FFFFFF !important;
        color: var(--ink) !important;
        border: 1px solid var(--input-border) !important;
    }
    li[data-baseweb="option"],
    [role="option"] {
        background-color: #FFFFFF !important;
        color: var(--ink) !important;
    }
    li[data-baseweb="option"]:hover,
    [role="option"]:hover,
    li[data-baseweb="option"][aria-selected="true"],
    [role="option"][aria-selected="true"] {
        background-color: #E7F0E5 !important;
        color: var(--forest-deep) !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-top: 4px solid var(--leaf) !important;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(38, 56, 47, 0.045);
        min-height: 120px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600 !important; }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: var(--forest-deep) !important;
        font-family: 'Manrope', sans-serif !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetric"] [data-testid="stTooltipIcon"] svg { color: var(--muted) !important; }

    div.stButton > button,
    div.stButton > button[kind="primary"],
    div.stButton > button[kind="secondary"],
    [data-testid="stFormSubmitButton"] > button {
        background: var(--forest) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--forest) !important;
        border-radius: 11px !important;
        padding: 0.68rem 1rem !important;
        font-weight: 700 !important;
        transition: all 0.2s ease;
    }
    div.stButton > button p,
    div.stButton > button span,
    [data-testid="stFormSubmitButton"] > button p,
    [data-testid="stFormSubmitButton"] > button span {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div.stButton > button:hover,
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[kind="secondary"]:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        background: var(--terracotta) !important;
        border-color: var(--terracotta) !important;
        color: #FFFFFF !important;
    }
    div.stButton > button:focus,
    [data-testid="stFormSubmitButton"] > button:focus {
        box-shadow: 0 0 0 0.2rem rgba(92, 141, 104, 0.28) !important;
    }

    [data-testid="stSidebar"] div.stButton > button {
        justify-content: flex-start !important;
        border-radius: 10px !important;
        padding: 0.55rem 0.9rem !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        background: transparent !important;
        border: 1px solid transparent !important;
        color: var(--forest-deep) !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] p,
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] span {
        color: var(--forest-deep) !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background: #D4E3D1 !important;
        border-color: #BCD0B8 !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #244B3A, #366A52) !important;
        border: 1px solid #244B3A !important;
        box-shadow: 0 4px 12px rgba(36, 75, 58, 0.18) !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] p,
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] span {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        font-size: 13.5px !important;
    }

    [data-testid="stTabs"] [role="tab"] {
        color: var(--muted) !important;
        font-weight: 600 !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: var(--forest-deep) !important;
        font-weight: 700 !important;
    }

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 10px;
        box-shadow: 0 5px 18px rgba(38, 56, 47, 0.035);
    }

    [data-testid="stProgressBar"] > div > div { background-color: var(--leaf) !important; }
    hr { border-color: var(--line) !important; }

    .brand-logo-card {
        background: #FFFFFF;
        border: 1px solid #C8D6C5;
        border-radius: 18px;
        padding: 14px 16px 10px 16px;
        margin-bottom: 16px;
        text-align: center;
        box-shadow: 0 6px 18px rgba(36, 75, 58, 0.07);
    }
    .brand-logo-card img {
        width: 155px;
        max-width: 100%;
        height: auto;
        display: block;
        margin: 0 auto;
    }
    .sidebar-section-title {
        color: var(--muted) !important;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin: 4px 0 8px 4px;
    }
    .sidebar-info-card {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid #C8D6C5;
        border-radius: 14px;
        padding: 13px 15px;
        color: var(--ink) !important;
        font-size: 0.82rem;
        line-height: 1.85;
        box-shadow: 0 4px 12px rgba(36, 75, 58, 0.04);
    }
    .sidebar-badge {
        display: inline-block;
        background: #E3EFE0;
        color: var(--forest-deep) !important;
        border: 1px solid #C4D6BF;
        border-radius: 7px;
        padding: 1px 8px;
        font-weight: 700;
        font-size: 0.76rem;
    }

    .hero {
        background: linear-gradient(125deg, #E3EFE0 0%, #EDF4EA 55%, #F4EFE2 100%);
        border-radius: 18px; padding: 20px 26px; margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(36, 75, 58, 0.06);
        border: 1px solid #C8D9C4;
        border-left: 6px solid var(--forest);
    }
    .hero-eyebrow { color: #3D6B52 !important; font-size: 11px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 5px; }
    .hero-title { color: var(--forest-deep) !important; font-family: 'Manrope', sans-serif; font-size: clamp(19px, 1.85vw, 24px); line-height: 1.25; font-weight: 800; margin-bottom: 4px; }
    .hero-text { color: #3E5247 !important; font-size: 14px; max-width: 780px; line-height: 1.6; }

    .section-heading { color: var(--forest-deep) !important; font-family: 'Manrope', sans-serif; font-size: 16px; font-weight: 800; margin: 1rem 0 0.25rem 0; }
    .section-subtitle { color: var(--muted) !important; font-size: 13px; margin-bottom: 0.75rem; }
    .dashboard-note { background: #F0EBDD; border: 1px solid #E8DFC9; border-radius: 13px; padding: 12px 15px; color: #4D412B !important; font-size: 13px; line-height: 1.55; }
    .dashboard-note b { color: #3B311E !important; }
    .result-card { background: linear-gradient(135deg, #EAF2E7, #F4F0E4); border: 1px solid #DCE7D6; border-radius: 16px; padding: 20px; margin-bottom: 1rem; }
    .small-muted, .small-muted b { color: var(--muted) !important; font-size: 0.82rem; line-height: 1.7; }

    @media (max-width: 700px) {
        .block-container { padding-top: 1rem; }
        .hero { padding: 22px 20px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Chargement des modèles sauvegardés par Agricu.py (mis en cache)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement des modèles depuis models/...")
def charger_backend():
    if not os.path.exists("models/metadata.joblib") or not os.path.exists("models/best_clf_model_compressed.joblib"):
        import Agricu  # génère models/ si pas encore exécuté

    meta = joblib.load("models/metadata.joblib")
    return {
        "meta": meta,
        "donnees": pd.read_csv("models/donnees_eda.csv"),
        "best_reg": joblib.load("models/best_reg_model.joblib"),
        "best_clf": joblib.load("models/best_clf_model_compressed.joblib"),
        "scaler_reg": joblib.load("models/scaler_reg.joblib"),
        "scaler_clf": joblib.load("models/scaler_clf.joblib"),
        "encoder": joblib.load("models/encoder.joblib"),
        "le": joblib.load("models/label_encoder.joblib"),
    }


def encoder_lignes(df, backend, scaler=None):
    """Applique l'encodeur One-Hot (et le StandardScaler si requis) d'Agricu.py."""
    meta = backend["meta"]
    cat_cols = meta["cat_cols"]
    encoded = backend["encoder"].transform(df[cat_cols])
    df_enc = pd.DataFrame(encoded, columns=backend["encoder"].get_feature_names_out(cat_cols), index=df.index)
    complet = pd.concat([df.drop(columns=cat_cols), df_enc], axis=1)
    complet = complet.reindex(columns=meta["feature_columns"], fill_value=0.0)
    return scaler.transform(complet) if scaler is not None else complet


def champ(col, label, meta, entier=False, pas=0.1, aide=None):
    mini, maxi = meta["num_ranges"][col]
    med = meta["num_medians"][col]
    if entier:
        return st.number_input(label, int(mini), int(maxi), int(round(med)), step=1, help=aide)
    return st.number_input(label, float(mini), float(maxi), round(float(med), 1), step=float(pas), help=aide)


def style_plotly(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", color="#1F3128", size=12),
        title_font=dict(family="Manrope, sans-serif", color="#18392D", size=16),
        legend=dict(font=dict(color="#1F3128"), title_font=dict(color="#18392D")),
        coloraxis_colorbar=dict(tickfont=dict(color="#1F3128"), title_font=dict(color="#18392D")),
    )
    fig.update_xaxes(
        tickfont=dict(color="#1F3128", size=12),
        title_font=dict(color="#18392D", size=13),
        gridcolor="#EEF0E9",
        zerolinecolor="#DCE2D4",
    )
    fig.update_yaxes(
        tickfont=dict(color="#1F3128", size=12),
        title_font=dict(color="#18392D", size=13),
        gridcolor="#EEF0E9",
        zerolinecolor="#DCE2D4",
    )
    return fig


B = charger_backend()
meta, donnees, le = B["meta"], B["donnees"], B["le"]
opts = {c: sorted(donnees[c].dropna().unique().tolist()) for c in meta["cat_cols"]}


# ---------------------------------------------------------------------
# Menu (Sidebar)
# ---------------------------------------------------------------------
PAGES = ["🌱 Prédiction", "📊 Exploration des données", "🎯 Performance des modèles", "ℹ️ À propos"]
if "selected_page" not in st.session_state:
    st.session_state.selected_page = PAGES[0]

with st.sidebar:
    if os.path.exists("assets/logo.png"):
        with open("assets/logo.png", "rb") as _f:
            _logo_b64 = base64.b64encode(_f.read()).decode("utf-8")
        st.markdown(
            f'<div class=""><img src="data:image/png;base64,{_logo_b64}" alt="Logo" style="width: 200px; height: auto; margin-left: 15px;padding-bottom: 25px "></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-section-title">Menu</div>', unsafe_allow_html=True)
    for p in PAGES:
        if st.button(
            p,
            key=f"nav_{p}",
            width="stretch",
            type="primary" if st.session_state.selected_page == p else "secondary",
        ):
            st.session_state.selected_page = p
            st.rerun()

    st.divider()
    st.markdown(
        f"""
        <div class="">
            <div style="font-size:0.70rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#4E5E54; margin-bottom:6px;">
                Modèles actifs
            </div>
            <div>🌱 Culture : <span class="sidebar-badge">{meta['best_clf_name']}</span></div>
            <div>📈 Rendement : <span class="sidebar-badge">{meta['best_reg_name']}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

page = st.session_state.selected_page


# =====================================================================
# PAGE 1 : PRÉDICTION
# =====================================================================
if page == "🌱 Prédiction":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">SMART AGRICULTURE • MACHINE LEARNING</div>
            <div class="hero-title">Des décisions agricoles plus précises, de meilleurs rendements 🌱</div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("formulaire"):
        st.markdown('<div class="section-heading">🌾 Parcelle</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        zone = c1.selectbox("Zone climatique", opts["zone_climatique"], index=min(2, len(opts["zone_climatique"]) - 1))
        sol = c2.selectbox("Type de sol", opts["type_sol"])
        with c3:
            altitude = champ("altitude_m", "Altitude (m)", meta, pas=10)

        st.markdown('<div class="section-heading">☀️ Climat de la saison</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            temp_moy = champ("temp_moyenne_c", "Température moyenne (°C)", meta)
            temp_min = champ("temp_min_c", "Température minimale (°C)", meta)
        with c2:
            temp_max = champ("temp_max_c", "Température maximale (°C)", meta)
            pluie = champ("pluviometrie_mm", "Pluviométrie (mm)", meta, pas=10)
        with c3:
            humidite = champ("humidite_pct", "Humidité de l'air (%)", meta)
            soleil = champ("ensoleillement_h_jour", "Ensoleillement (h/jour)", meta)
        with c4:
            extremes = champ("evenements_extremes", "Événements extrêmes (nombre)", meta, entier=True)

        st.markdown('<div class="section-heading">🪴 Sol</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ph = champ("ph_sol", "pH du sol", meta)
            matiere = champ("matiere_organique_pct", "Matière organique (%)", meta)
        with c2:
            azote = champ("azote_N_kg_ha", "Azote N (kg/ha)", meta, pas=5)
            phosphore = champ("phosphore_P_kg_ha", "Phosphore P (kg/ha)", meta, pas=5)
        with c3:
            potassium = champ("potassium_K_kg_ha", "Potassium K (kg/ha)", meta, pas=5)
            hum_sol = champ("humidite_sol_pct", "Humidité du sol (%)", meta)
        with c4:
            ravageurs = champ("indice_ravageurs", "Indice de ravageurs (0-100)", meta)

        st.markdown('<div class="section-heading">🧑‍🌾 Pratiques agricoles</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            irrigation = st.checkbox("Irrigation", value=True)
            irrig_mm = champ("irrigation_mm", "Eau d'irrigation (mm)", meta, pas=10,
                             aide="Ignoré si l'irrigation est décochée")
        with c2:
            engrais = champ("engrais_kg_ha", "Engrais (kg/ha)", meta, pas=5)
            legumineuse = st.checkbox("Légumineuse la saison précédente", value=False)
        with c3:
            pesticides = st.selectbox("Usage de pesticides", opts["usage_pesticides"],
                                      index=min(1, len(opts["usage_pesticides"]) - 1))
        with c4:
            mois = st.selectbox("Mois de semis", MOIS, index=9)

        st.divider()
        valider = st.form_submit_button("🔍 Lancer la prédiction", width="stretch")

    if valider:
        ligne = {
            "annee": int(round(meta["num_medians"]["annee"])),
            "zone_climatique": zone, "type_sol": sol, "usage_pesticides": pesticides,
            "culture": meta["default_culture"],
            "altitude_m": altitude, "temp_moyenne_c": temp_moy, "temp_min_c": temp_min,
            "temp_max_c": temp_max, "pluviometrie_mm": pluie, "humidite_pct": humidite,
            "ensoleillement_h_jour": soleil, "ph_sol": ph, "matiere_organique_pct": matiere,
            "azote_N_kg_ha": azote, "phosphore_P_kg_ha": phosphore, "potassium_K_kg_ha": potassium,
            "humidite_sol_pct": hum_sol, "irrigation": int(irrigation),
            "irrigation_mm": irrig_mm if irrigation else 0.0, "engrais_kg_ha": engrais,
            "precedent_legumineuse": int(legumineuse), "indice_ravageurs": ravageurs,
            "evenements_extremes": extremes, "mois_semis": MOIS.index(mois) + 1,
        }

        cultures = le.inverse_transform(B["best_clf"].classes_.astype(int))
        X_clf_in = encoder_lignes(pd.DataFrame([ligne]), B, B["scaler_clf"] if meta["best_clf_scaled"] else None)
        probas = B["best_clf"].predict_proba(X_clf_in)[0]

        df_reg = pd.DataFrame([{**ligne, "culture": c} for c in cultures])
        X_reg_in = encoder_lignes(df_reg, B, B["scaler_reg"] if meta["best_reg_scaled"] else None)
        preds_reg = np.clip(B["best_reg"].predict(X_reg_in), 0, None)

        resultat = pd.DataFrame({
            "Culture": cultures,
            "Probabilité (%)": probas * 100,
            "Rendement estimé (t/ha)": preds_reg,
            "% du potentiel": [min(100.0, 100 * r / meta["rendement_ref"][c]) for c, r in zip(cultures, preds_reg)],
        }).sort_values("Probabilité (%)", ascending=False).reset_index(drop=True)

        meilleure = resultat.loc[0]
        st.markdown("---")
        st.markdown('<div class="section-heading">✅ Résultat</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="result-card">
                <div class="small-muted">RECOMMANDATION PRINCIPALE</div>
                <div style="font-family:Manrope,sans-serif;font-size:1.85rem;font-weight:800;color:#173F2B;">
                    🌾 {str(meilleure['Culture']).capitalize()}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Culture recommandée", meilleure["Culture"])
        m2.metric("Confiance du modèle", f"{meilleure['Probabilité (%)']:.0f} %")
        m3.metric("Rendement estimé", f"{meilleure['Rendement estimé (t/ha)']:.1f} t/ha")

        if meilleure["Probabilité (%)"] < 50:
            st.warning("La confiance du modèle est modérée : plusieurs cultures sont envisageables, "
                       "comparez les alternatives ci-dessous.")

        g1, g2 = st.columns(2)
        fig1 = px.bar(resultat.head(6).sort_values("Probabilité (%)"), x="Probabilité (%)", y="Culture",
                      orientation="h", title="Cultures les plus adaptées",
                      color="Probabilité (%)", color_continuous_scale="Greens")
        fig1.update_layout(coloraxis_showscale=False, height=380)
        g1.plotly_chart(style_plotly(fig1), width="stretch")

        fig2 = px.bar(resultat.sort_values("% du potentiel"), x="% du potentiel", y="Culture",
                      orientation="h", title="Rendement estimé par rapport au potentiel de la culture",
                      color="% du potentiel", color_continuous_scale="YlGn")
        fig2.update_layout(coloraxis_showscale=False, height=380)
        g2.plotly_chart(style_plotly(fig2), width="stretch")

        st.markdown('<div class="section-heading">📋 Détail pour les 12 cultures</div>', unsafe_allow_html=True)
        st.dataframe(
            resultat, width="stretch", hide_index=True,
            column_config={
                "Probabilité (%)": st.column_config.ProgressColumn("Probabilité (%)", min_value=0, max_value=100, format="%.1f"),
                "Rendement estimé (t/ha)": st.column_config.NumberColumn(format="%.2f"),
                "% du potentiel": st.column_config.ProgressColumn("% du potentiel", min_value=0, max_value=100, format="%.0f"),
            })
        st.markdown(
            """
            <div class="dashboard-note">
                <b>Note :</b> Le rendement dépend beaucoup de la culture (≈ 1 t/ha pour le pois chiche,
                ≈ 30 t/ha pour la betterave) : la colonne « % du potentiel » permet de comparer les cultures entre elles.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =====================================================================
# PAGE 2 : EXPLORATION DES DONNÉES
# =====================================================================
elif page == "📊 Exploration des données":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">EXPLORATION DES DONNÉES</div>
            <div class="hero-title">Exploration des données 📊</div>
            
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🌾 Parcelles", f"{len(donnees):,}".replace(",", " "))
    k2.metric("🌱 Cultures", donnees["culture"].nunique())
    k3.metric("📍 Zones climatiques", donnees["zone_climatique"].nunique())
    k4.metric("📈 Rendement moyen", f"{donnees['rendement_t_ha'].mean():.1f} t/ha")

    t1, t2, t3, t4, t5 = st.tabs(["Rendement par culture", "Cultures par zone",
                                  "Climat et rendement", "Corrélations", "Données"])

    with t1:
        donnees_vis = donnees[(donnees["rendement_t_ha"] > 0) & (donnees["rendement_t_ha"] <= 100)]
        fig = px.box(donnees_vis, x="culture", y="rendement_t_ha", color="culture",
                     title="Distribution du rendement (t/ha) par culture")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Rendement (t/ha)")
        st.plotly_chart(style_plotly(fig), width="stretch")

    with t2:
        tableau = pd.crosstab(donnees["zone_climatique"], donnees["culture_recommandee"], normalize="index") * 100
        fig = px.imshow(tableau.round(1), text_auto=".0f", aspect="auto", color_continuous_scale="Greens",
                        title="Culture recommandée selon la zone climatique (% des parcelles)")
        st.plotly_chart(style_plotly(fig), width="stretch")

        fig = px.histogram(donnees, x="type_sol", color="zone_climatique", barmode="group",
                           title="Répartition des types de sol par zone")
        st.plotly_chart(style_plotly(fig), width="stretch")

    with t3:
        colonnes = ["temp_moyenne_c", "pluviometrie_mm", "humidite_pct", "ph_sol", "azote_N_kg_ha",
                    "phosphore_P_kg_ha", "potassium_K_kg_ha", "engrais_kg_ha", "irrigation_mm"]
        c1, c2 = st.columns(2)
        variable = c1.selectbox("Variable", colonnes)
        culture = c2.selectbox("Culture", opts["culture"])
        sous = donnees[(donnees["culture"] == culture) & (donnees["rendement_t_ha"] > 0) & (donnees["rendement_t_ha"] <= 100)]
        q_low, q_high = sous[variable].quantile([0.005, 0.995])
        sous = sous[sous[variable].between(q_low, q_high)]
        sous = sous.sample(min(3000, len(sous)), random_state=0)
        fig = px.scatter(sous, x=variable, y="rendement_t_ha", color="zone_climatique", opacity=0.6,
                         title=f"Rendement du/de la {culture.lower()} en fonction de {variable}")
        st.plotly_chart(style_plotly(fig), width="stretch")

    with t4:
        numeriques = donnees.select_dtypes("number").drop(columns=["id_parcelle", "annee"], errors="ignore")
        fig = px.imshow(numeriques.corr().round(2), text_auto=False, aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Matrice de corrélation")
        fig.update_layout(height=650)
        st.plotly_chart(style_plotly(fig), width="stretch")

    with t5:
        st.dataframe(donnees.head(200), width="stretch")
        st.caption("Aperçu des 200 premières lignes du jeu de données (Agricu.py).")


# =====================================================================
# PAGE 3 : PERFORMANCE DES MODÈLES
# =====================================================================
elif page == "🎯 Performance des modèles":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">ÉVALUATION & SURAPPRENTISSAGE</div>
            <div class="hero-title">Performance des modèles </div>
            
        </div>
        """,
        unsafe_allow_html=True,
    )

    reg_df, reg_over = meta["regression_results"], meta["reg_overfitting_df"]
    clf_df, clf_over = meta["classification_results"], meta["clf_overfitting_df"]
    tab1, tab2 = st.tabs(["📈 Régression (rendement)", "🏷️ Classification (culture)"])

    with tab1:
        st.success(f"Meilleur modèle : **{meta['best_reg_name']}**  |  "
                   f"R² = {reg_df.loc[0, 'R2 Score']:.3f}  |  RMSE = {reg_df.loc[0, 'RMSE']:.2f} t/ha  |  "
                   f"MAE = {reg_df.loc[0, 'MAE']:.2f} t/ha")
        st.dataframe(reg_over.round(3), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        fig = px.bar(reg_df.sort_values("R2 Score"), x="R2 Score", y="Model", orientation="h",
                     title="R²", color="R2 Score", color_continuous_scale="Greens")
        fig.update_layout(coloraxis_showscale=False)
        c1.plotly_chart(style_plotly(fig), width="stretch")

        dff = reg_over.melt(id_vars="Model", value_vars=["Train RMSE", "Test RMSE"], var_name="Jeu", value_name="RMSE")
        fig = px.bar(dff, x="Model", y="RMSE", color="Jeu", barmode="group",
                     color_discrete_sequence=["#5C8D68", "#C77D5B"],
                     title="RMSE entraînement vs test (détection du surapprentissage)")
        c2.plotly_chart(style_plotly(fig), width="stretch")

        y_te_r, y_pr_r = meta["y_test_reg"], meta["y_pred_best_reg"]
        rvp_all = pd.DataFrame({"Réel (t/ha)": y_te_r, "Prédit (t/ha)": y_pr_r})
        rvp_all = rvp_all[(rvp_all["Réel (t/ha)"] > 0) & (rvp_all["Réel (t/ha)"] <= 100)]
        rvp = rvp_all.sample(min(2000, len(rvp_all)), random_state=0)
        fig = px.scatter(rvp, x="Réel (t/ha)", y="Prédit (t/ha)", opacity=0.5,
                         color_discrete_sequence=["#244B3A"], title="Rendement réel vs prédit")
        maxi = float(max(rvp["Réel (t/ha)"].max(), rvp["Prédit (t/ha)"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=maxi, y1=maxi, line=dict(color="#C77D5B", dash="dash"))
        st.plotly_chart(style_plotly(fig), width="stretch")

    with tab2:
        st.success(f"Meilleur modèle : **{meta['best_clf_name']}**  |  "
                   f"Accuracy = {clf_df.loc[0, 'Accuracy']:.3f}  |  F1 = {clf_df.loc[0, 'F1 Score']:.3f}  |  "
                   f"CV (RF 5-fold) = {meta['cv_scores'].mean():.3f} ± {meta['cv_scores'].std():.3f}")
        st.dataframe(clf_over.round(3), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        fig = px.bar(clf_df.sort_values("F1 Score"), x="F1 Score", y="Model", orientation="h",
                     title="F1 Score sur le jeu de test", color="F1 Score", color_continuous_scale="Greens")
        fig.update_layout(coloraxis_showscale=False)
        c1.plotly_chart(style_plotly(fig), width="stretch")

        dff = clf_over.melt(id_vars="Model", value_vars=["Train Accuracy", "Test Accuracy"],
                            var_name="Jeu", value_name="Accuracy")
        fig = px.bar(dff, x="Model", y="Accuracy", color="Jeu", barmode="group",
                     color_discrete_sequence=["#5C8D68", "#C77D5B"],
                     title="Accuracy entraînement vs test (surapprentissage)")
        c2.plotly_chart(style_plotly(fig), width="stretch")

        y_te_c, y_pr_c = meta["y_test_clf"], meta["y_pred_best_clf"]
        cm = pd.DataFrame(confusion_matrix(y_te_c, y_pr_c), index=le.classes_, columns=le.classes_)
        fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Greens",
                        labels=dict(x="Culture prédite", y="Culture réelle"),
                        title="Matrice de confusion du meilleur modèle")
        fig.update_layout(height=600)
        st.plotly_chart(style_plotly(fig), width="stretch")

        par_classe = pd.DataFrame({
            "culture": le.classes_,
            "Précision": precision_score(y_te_c, y_pr_c, average=None, zero_division=0),
            "Rappel": recall_score(y_te_c, y_pr_c, average=None, zero_division=0),
        }).melt(id_vars="culture", var_name="Mesure", value_name="Score")
        fig = px.bar(par_classe, x="culture", y="Score", color="Mesure", barmode="group",
                     color_discrete_sequence=["#5C8D68", "#C77D5B"],
                     title="Précision et rappel par culture")
        st.plotly_chart(style_plotly(fig), width="stretch")


# =====================================================================
# PAGE 4 : À PROPOS
# =====================================================================
else:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">DOCUMENTATION</div>
            <div class="hero-title">À propos du projet ℹ️</div>
            <div class="hero-text">
                Aider un agriculteur à choisir la culture la mieux adaptée à sa parcelle et à anticiper
                son rendement à partir du climat, du sol et de ses pratiques agricoles.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("""
**Deux tâches de machine learning (via `Agricu.py`)**
- **Classification** : prédire la culture recommandée parmi 12 cultures (Decision Tree, Random Forest, KNN, Logistic Regression, XGBoost, Stacking).
- **Régression** : estimer le rendement en tonnes par hectare (Linear Regression, Decision Tree, Random Forest, XGBoost, Stacking).

**Pipeline**
1. Nettoyage et exploration de `data/dataset_rendement_agricole.csv` (valeurs manquantes, doublons, formats, encodage One-Hot).
2. Normalisation (`StandardScaler`) pour les modèles linéaires / basés sur la distance.
3. Entraînement, contrôle du surapprentissage (Train vs Test + validation croisée 5-fold) et comparaison des modèles.
4. Sauvegarde des meilleurs modèles dans `models/` et déploiement dans cette interface Streamlit.
""")
    st.markdown(
        """
        <div class="dashboard-note">
            <b>Données :</b> Jeu de données <b>synthétique</b> généré à partir de règles agronomiques approximatives :
            il sert à démontrer la méthode et ne remplace pas des mesures réelles.
        </div>
        """,
        unsafe_allow_html=True,
    )
