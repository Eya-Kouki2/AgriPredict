import streamlit as st
import pandas as pd
import numpy as np
import joblib
import altair as alt
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# Must be the first Streamlit command
# ==========================================

st.set_page_config(
    page_title="AgriSmart | Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# ==========================================
# CUSTOM DESIGN
# ==========================================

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
        background: rgba(247, 246, 239, 0.96) !important;
        color: var(--forest-deep) !important;
    }
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stHeader"] svg,
    [data-testid="stToolbar"] * {
        color: var(--forest-deep) !important;
        fill: currentColor;
    }

    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }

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
        background: linear-gradient(180deg, #E8EFE5 0%, #DFE9DD 100%) !important;
        border-right: 1px solid #C8D6C5 !important;
        color: var(--ink) !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h5,
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: var(--forest-deep) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 0.55rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.45rem 0.55rem;
        border-radius: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #D4E3D1 !important; }
    [data-testid="stSidebar"] hr { border-color: #C5D4C2 !important; }

    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] span {
        color: var(--forest-deep) !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background-color: #FFFFFF !important;
        border-color: var(--input-border) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }
    div[data-baseweb="input"] input {
        background-color: #FFFFFF !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        font-weight: 500 !important;
    }
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"],
    div[data-baseweb="input"] button {
        background-color: #EFF4EC !important;
        color: var(--forest-deep) !important;
        border-color: var(--input-border) !important;
    }
    [data-testid="stNumberInputStepDown"]:hover,
    [data-testid="stNumberInputStepUp"]:hover,
    div[data-baseweb="input"] button:hover {
        background-color: #DDE8D9 !important;
        color: var(--forest-deep) !important;
    }
    div[data-baseweb="input"] button svg {
        fill: var(--forest-deep) !important;
        color: var(--forest-deep) !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: var(--input-border) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] div {
        color: var(--ink) !important;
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
    div.stButton > button[kind="secondary"] {
        background: var(--forest) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--forest) !important;
        border-radius: 11px !important;
        padding: 0.68rem 1rem !important;
        font-weight: 700 !important;
        transition: all 0.2s ease;
    }
    div.stButton > button p,
    div.stButton > button span {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div.stButton > button:hover,
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[kind="secondary"]:hover {
        background: var(--terracotta) !important;
        border-color: var(--terracotta) !important;
        color: #FFFFFF !important;
    }
    div.stButton > button:focus { box-shadow: 0 0 0 0.2rem rgba(92, 141, 104, 0.28) !important; }
    [data-testid="stProgressBar"] > div > div { background-color: var(--leaf) !important; }
    hr { border-color: var(--line) !important; }

    .brand-lockup { display: flex; align-items: center; gap: 10px; padding: 0.2rem 0 1.4rem 0.2rem; }
    .brand-icon {
        display: flex; align-items: center; justify-content: center;
        width: 44px; height: 44px; border-radius: 14px;
        background: linear-gradient(135deg, #D7E7D2, #F0E6CF); font-size: 23px;
    }
    .brand-name { color: var(--forest-deep) !important; font-family: 'Manrope', sans-serif; font-size: 1.25rem; line-height: 1.2; font-weight: 800; }
    .brand-caption { color: #536359 !important; font-size: 0.70rem; margin-top: 3px; letter-spacing: 0.04em; font-weight: 600; }

    .hero {
        background: linear-gradient(112deg, #1E4635 0%, #376D4D 58%, #78966A 100%);
        border-radius: 23px; padding: 32px 36px; color: #FFFFFF !important; margin-bottom: 1.5rem;
        box-shadow: 0 12px 28px rgba(36, 75, 58, 0.15);
        border: 1px solid rgba(255,255,255,0.18);
    }
    .hero-eyebrow { color: #E4D7B6 !important; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 10px; }
    .hero-title { color: #FFFFFF !important; font-family: 'Manrope', sans-serif; font-size: clamp(1.65rem, 3vw, 2.4rem); line-height: 1.2; font-weight: 800; margin-bottom: 10px; }
    .hero-text { color: #F0F4EB !important; font-size: 1rem; max-width: 740px; line-height: 1.7; }

    .section-heading { color: var(--forest-deep) !important; font-family: 'Manrope', sans-serif; font-size: 1.12rem; font-weight: 800; margin: 1.45rem 0 0.2rem 0; }
    .section-subtitle { color: var(--muted) !important; font-size: 0.88rem; margin-bottom: 0.8rem; }
    .service-card {
        background: linear-gradient(145deg, #FFFFFF 0%, #F5F7F0 100%);
        border: 1px solid var(--line); border-radius: 18px; padding: 22px 23px;
        min-height: 190px; box-shadow: 0 5px 18px rgba(38, 56, 47, 0.045);
    }
    .service-icon {
        width: 46px; height: 46px; display: flex; align-items: center; justify-content: center;
        background: #E8F0E5; border: 1px solid #DCE8D8; border-radius: 14px;
        font-size: 23px; margin-bottom: 14px;
    }
    .service-title { color: var(--forest-deep) !important; font-family: 'Manrope', sans-serif; font-size: 1.02rem; font-weight: 800; margin-bottom: 7px; }
    .service-description { color: var(--muted) !important; font-size: 0.87rem; line-height: 1.6; min-height: 43px; }
    .dashboard-note { background: #F0EBDD; border: 1px solid #E8DFC9; border-radius: 13px; padding: 13px 16px; color: #4D412B !important; font-size: 0.84rem; line-height: 1.6; }
    .dashboard-note b { color: #3B311E !important; }
    .result-card { background: linear-gradient(135deg, #EAF2E7, #F4F0E4); border: 1px solid #DCE7D6; border-radius: 16px; padding: 20px; }
    .small-muted, .small-muted b { color: var(--muted) !important; font-size: 0.82rem; }

    [data-testid="stVegaLiteChart"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 15px; padding: 10px; }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1rem;
        }
        .hero {
            padding: 23px 21px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# DATA LOADERS
# ==========================================

@st.cache_data
def load_crop_data():
    return pd.read_csv(DATA_DIR / "Crop_recommendation.csv")


@st.cache_data
def load_yield_data():
    df = pd.read_csv(DATA_DIR / "yield_df.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


@st.cache_resource
def load_crop_model():
    model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
    encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    return model, encoder


@st.cache_resource
def load_yield_model():
    model = joblib.load(MODEL_DIR / "stack_model.pkl")
    feature_columns = joblib.load(MODEL_DIR / "yield_feature_columns.pkl")
    return model, feature_columns


# ==========================================
# NAVIGATION CALLBACK
# ==========================================

def navigate_to(destination):
    st.session_state["selected_page"] = destination


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-icon">🌱</div>
            <div>
                <div class="brand-name">AgriSmart</div>
                <div class="brand-caption">SMART AGRICULTURE PLATFORM</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("##### MENU")

    page = st.radio(
        "Navigate",
        ["Dashboard", "Crop Recommendation", "Yield Prediction"],
        label_visibility="collapsed",
        key="selected_page"
    )

    st.divider()
    st.markdown(
        """
        <div class="small-muted">
            <b>AgriSmart</b><br>
            Data-driven decisions for smarter farming.
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">SMART AGRICULTURE • MACHINE LEARNING</div>
            <div class="hero-title">Welcome to AgriSmart 🌱</div>
            <div class="hero-text">
                Your intelligent assistant for smarter agricultural decisions.
                Explore crop recommendations and estimate agricultural yield
                using soil, climate and historical agricultural data.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        crop_df = load_crop_data()
        yield_df = load_yield_data()

        crop_count = int(crop_df["label"].nunique())
        yield_records = int(len(yield_df))
        country_count = int(yield_df["Area"].nunique())
        yield_crop_count = int(yield_df["Item"].nunique())

        st.markdown('<div class="section-heading">AgriSmart at a glance</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Overview of the datasets currently powering the platform.</div>',
            unsafe_allow_html=True
        )

        metric_cols = st.columns(4)
        metrics = [
            ("🌾", "Crop categories", f"{crop_count}", "Crop recommendation dataset"),
            ("📚", "Yield records", f"{yield_records:,}", "Historical agricultural records"),
            ("📍", "Countries / areas", f"{country_count}", "Locations in the yield dataset"),
            ("🌱", "Yield crop types", f"{yield_crop_count}", "Crop types in the yield dataset"),
        ]

        for col, (emoji, label, value, help_text) in zip(metric_cols, metrics):
            with col:
                st.metric(label=f"{emoji} {label}", value=value, help=help_text)

        st.markdown('<div class="section-heading">Agricultural insights</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Explore the crop categories and yield patterns represented in your data.</div>',
            unsafe_allow_html=True
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Crop distribution**")
            crop_distribution = (
                crop_df["label"]
                .value_counts()
                .head(10)
                .rename_axis("Crop")
                .to_frame("Number of samples")
            )
            crop_chart_data = crop_distribution.reset_index()
            crop_chart = (
                alt.Chart(crop_chart_data)
                .mark_bar(cornerRadiusEnd=6, color="#6F9670")
                .encode(
                    x=alt.X("Number of samples:Q", title="Number of samples", axis=alt.Axis(grid=True, gridColor="#EEF0E9", labelColor="#647267", titleColor="#526257")),
                    y=alt.Y("Crop:N", sort="-x", title=None, axis=alt.Axis(labelColor="#526257", ticks=False, domain=False)),
                    tooltip=[alt.Tooltip("Crop:N"), alt.Tooltip("Number of samples:Q", format=",")]
                )
                .properties(height=290, background="#FFFFFF")
                .configure_view(strokeOpacity=0)
                .configure_axis(grid=False, labelFont="DM Sans", titleFont="DM Sans")
            )
            st.altair_chart(crop_chart, use_container_width=True)
            st.caption("Top 10 crop categories by number of samples in the crop recommendation dataset.")

        with chart_col2:
            st.markdown("**Average yield by crop**")
            average_yield = (
                yield_df.groupby("Item")["hg/ha_yield"]
                .mean()
                .div(10000)
                .sort_values(ascending=False)
                .head(10)
                .sort_values(ascending=True)
                .rename("Average yield (tonnes/ha)")
                .to_frame()
            )
            yield_chart_data = average_yield.reset_index()
            yield_chart = (
                alt.Chart(yield_chart_data)
                .mark_bar(cornerRadiusEnd=6, color="#C58A61")
                .encode(
                    x=alt.X("Average yield (tonnes/ha):Q", title="Average yield (tonnes/ha)", axis=alt.Axis(grid=True, gridColor="#EEF0E9", labelColor="#647267", titleColor="#526257")),
                    y=alt.Y("Item:N", sort="-x", title=None, axis=alt.Axis(labelColor="#526257", ticks=False, domain=False)),
                    tooltip=[alt.Tooltip("Item:N"), alt.Tooltip("Average yield (tonnes/ha):Q", format=".2f")]
                )
                .properties(height=290, background="#FFFFFF")
                .configure_view(strokeOpacity=0)
                .configure_axis(grid=False, labelFont="DM Sans", titleFont="DM Sans")
            )
            st.altair_chart(yield_chart, use_container_width=True)
            st.caption("Top 10 crop types by average historical yield, converted to tonnes per hectare.")

        st.markdown('<div class="section-heading">Explore AgriSmart services</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Choose a tool to support your agricultural decisions.</div>',
            unsafe_allow_html=True
        )

        service_col1, service_col2 = st.columns(2)

        with service_col1:
            st.markdown(
                """
                <div class="service-card">
                    <div class="service-icon">🌾</div>
                    <div class="service-title">Crop Recommendation</div>
                    <div class="service-description">
                        Find a suitable crop based on soil nutrients and environmental
                        conditions using the trained Random Forest model.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.button(
                "Explore Crop Recommendation →",
                use_container_width=True,
                key="go_crop",
                on_click=navigate_to,
                args=("Crop Recommendation",)
            )

        with service_col2:
            st.markdown(
                """
                <div class="service-card">
                    <div class="service-icon">📊</div>
                    <div class="service-title">Yield Prediction</div>
                    <div class="service-description">
                        Estimate crop productivity using historical yield, country,
                        crop type and environmental parameters.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.button(
                "Explore Yield Prediction →",
                use_container_width=True,
                key="go_yield",
                on_click=navigate_to,
                args=("Yield Prediction",)
            )

        st.markdown(
            """
            <div class="dashboard-note">
                <b>About the data:</b> Dashboard statistics and charts are calculated
                directly from the CSV datasets in your project. They describe the
                available dataset records and should not be interpreted as live
                measurements from farms.
            </div>
            """,
            unsafe_allow_html=True
        )

    except FileNotFoundError as error:
        st.error(f"A required dataset file could not be found: {error}")
        st.info("Check that both CSV files are inside your project's data folder.")


# ==========================================
# CROP RECOMMENDATION
# ==========================================

elif page == "Crop Recommendation":

    st.title("🌱 Crop Recommendation")
    st.write(
        "Enter the soil and environmental conditions to discover "
        "which crop the trained model recommends."
    )

    try:
        df_crop = load_crop_data()
        crop_model, crop_encoder = load_crop_model()

        features = list(crop_model.feature_names_in_)

        st.markdown("#### Agricultural parameters")
        input_data = {}
        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):
            with col1 if i % 2 == 0 else col2:
                min_value = float(df_crop[feature].min())
                max_value = float(df_crop[feature].max())
                default_value = float(df_crop[feature].median())

                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                    step=max((max_value - min_value) / 1000, 0.01),
                    format="%.2f"
                )

        st.divider()

        if st.button("🌱 Recommend Crop", type="primary"):
            input_df = pd.DataFrame([input_data], columns=features)
            prediction = crop_model.predict(input_df)
            recommended_crop = crop_encoder.inverse_transform(prediction)[0]

            probabilities = crop_model.predict_proba(input_df)[0]
            top_indices = np.argsort(probabilities)[::-1][:3]

            st.success("Crop recommendation generated.")
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="small-muted">MODEL RECOMMENDATION</div>
                    <div style="font-family:Manrope,sans-serif;font-size:2rem;font-weight:800;color:#173F2B;">
                        🌾 {recommended_crop.capitalize()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Top 3 model predictions")
            for index in top_indices:
                crop_name = crop_encoder.classes_[index]
                probability = float(probabilities[index])
                st.write(f"**{crop_name.capitalize()}** — {probability * 100:.2f}%")
                st.progress(probability)

            st.caption(
                "Model probabilities are estimates from the classifier; they do not guarantee "
                "that a crop will succeed under real farm conditions."
            )

    except FileNotFoundError as error:
        st.error(f"Required model or dataset file not found: {error}")


# ==========================================
# YIELD PREDICTION
# ==========================================

elif page == "Yield Prediction":

    st.title("📊 Agricultural Yield Prediction")
    st.write(
        "Enter the agricultural conditions to estimate expected crop yield. "
        "The prediction is produced by your trained Stacking Regressor."
    )

    try:
        df_yield = load_yield_data()
        yield_model, yield_feature_columns = load_yield_model()

        st.markdown("#### Agricultural parameters")
        col1, col2 = st.columns(2)

        with col1:
            year = st.number_input(
                "Year",
                min_value=int(df_yield["Year"].min()),
                max_value=int(df_yield["Year"].max()) + 20,
                value=int(df_yield["Year"].max()),
                step=1
            )

            rainfall = st.number_input(
                "Average rainfall (mm/year)",
                min_value=float(df_yield["average_rain_fall_mm_per_year"].min()),
                max_value=float(df_yield["average_rain_fall_mm_per_year"].max()),
                value=float(df_yield["average_rain_fall_mm_per_year"].median()),
                format="%.2f"
            )

            pesticides = st.number_input(
                "Pesticides (tonnes)",
                min_value=float(df_yield["pesticides_tonnes"].min()),
                max_value=float(df_yield["pesticides_tonnes"].max()),
                value=float(df_yield["pesticides_tonnes"].median()),
                format="%.2f"
            )

        with col2:
            temperature = st.number_input(
                "Average temperature (°C)",
                min_value=float(df_yield["avg_temp"].min()),
                max_value=float(df_yield["avg_temp"].max()),
                value=float(df_yield["avg_temp"].median()),
                format="%.2f"
            )

            area = st.selectbox(
                "Country / Area",
                sorted(df_yield["Area"].dropna().unique())
            )

            item = st.selectbox(
                "Crop type",
                sorted(df_yield["Item"].dropna().unique())
            )

        st.divider()

        if st.button("📊 Predict Yield", type="primary"):
            input_data = pd.DataFrame({
                "Year": [year],
                "average_rain_fall_mm_per_year": [rainfall],
                "pesticides_tonnes": [pesticides],
                "avg_temp": [temperature],
                "Area": [area],
                "Item": [item]
            })

            input_encoded = pd.get_dummies(
                input_data,
                columns=["Area", "Item"]
            )

            input_encoded = input_encoded.reindex(
                columns=yield_feature_columns,
                fill_value=0
            )

            prediction = yield_model.predict(input_encoded)
            predicted_yield = float(prediction[0])

            st.success("Yield prediction generated.")
            st.metric(
                label="Expected crop yield",
                value=f"{predicted_yield:.2f} tonnes/ha"
            )

            st.markdown("#### Selected parameters")
            details_col1, details_col2 = st.columns(2)
            with details_col1:
                st.write(f"**Year:** {year}")
                st.write(f"**Country / Area:** {area}")
                st.write(f"**Crop:** {item}")
            with details_col2:
                st.write(f"**Rainfall:** {rainfall:.2f} mm/year")
                st.write(f"**Pesticides:** {pesticides:.2f} tonnes")
                st.write(f"**Temperature:** {temperature:.2f} °C")

            st.caption(
                "Predictions for years outside the historical training period are extrapolations "
                "and should be interpreted with caution."
            )

    except FileNotFoundError as error:
        st.error(f"Required model or dataset file not found: {error}")
