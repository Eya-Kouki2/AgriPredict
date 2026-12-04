# -*- coding: utf-8 -*-
"""
INTERFACE STREAMLIT (connectée aux modèles sauvegardés par Agricu.py)
Lancer depuis le dossier du projet :
    streamlit run app.py
"""
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score

os.chdir(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(page_title="AgriPredict - Rendement et culture", page_icon="🌾", layout="wide")

MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
        "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]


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


B = charger_backend()
meta, donnees, le = B["meta"], B["donnees"], B["le"]
opts = {c: sorted(donnees[c].dropna().unique().tolist()) for c in meta["cat_cols"]}


# ---------------------------------------------------------------------
# Menu (Sidebar)
# ---------------------------------------------------------------------
PAGES = ["🌱 Prédiction", "📊 Exploration des données", "🤖 Performance des modèles", "ℹ️ À propos"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

st.markdown("""
<style>
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(76, 175, 80, 0.18);
}
[data-testid="stSidebarHeader"] {
    padding: 0.75rem 1rem 0 1rem !important;
    margin-bottom: 0 !important;
    min-height: 2rem !important;
}
[data-testid="stSidebarUserContent"] {
    padding-top: 0.25rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.85rem;
}
.agri-brand {
    background: linear-gradient(135deg, rgba(46, 125, 50, 0.28), rgba(27, 94, 32, 0.12));
    border: 1px solid rgba(76, 175, 80, 0.35);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.agri-brand-title { font-size: 1.4rem; font-weight: 700; margin: 0;font-family: 'Poppins', sans-serif; }
.agri-brand-sub { font-size: 0.8rem; opacity: 0.78; margin: 4px 0 0 0; }
.agri-nav-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; opacity: 0.6; margin: 6px 0 2px 4px;
}
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    border-radius: 10px;
    padding: 0.65rem 0.95rem;
    font-weight: 500;
    transition: all 0.15s ease;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent;
    border: 1px solid transparent;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: rgba(76, 175, 80, 0.12);
    border-color: rgba(76, 175, 80, 0.25);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(46, 125, 50, 0.42), rgba(46, 125, 50, 0.18));
    border: 1px solid rgba(76, 175, 80, 0.55);
    border-left: 4px solid #4caf50;
    color: inherit;
    font-weight: 600;
}
.agri-model-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 10px;
    padding: 14px 16px;
    margin-top: 8px;
    font-size: 0.84rem;
    line-height: 1.9;
}
.agri-badge {
    display: inline-block;
    background: rgba(76, 175, 80, 0.18);
    color: #81c784;
    border: 1px solid rgba(76, 175, 80, 0.35);
    border-radius: 6px;
    padding: 1px 8px;
    font-weight: 600;
    font-size: 0.78rem;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="margin-bottom: 25px;">
        <div class="agri-brand-title">🌾 Agri-Predict</div>
    </div>
    <div class="agri-nav-label" style="margin-bottom: 10px;">Navigation</div>
    """, unsafe_allow_html=True)

    for p in PAGES:
        if st.button(p, key=f"nav_{p}", width="stretch",
                     type="primary" if st.session_state.page == p else "secondary"):
            st.session_state.page = p
            st.rerun()

    st.markdown("<hr style='margin: 14px 0;padding: 15px 20px; opacity: 0.2;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="agri-model-card">
        <div style="opacity:0.65; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;">
            Modèles actifs
        </div>
        <div><span class="padding-right: 5px;">🌱 Culture : </span><span class="">{meta['best_clf_name']}</span></div>
        <div><span class="padding-right: 5px;">📈 Rendement : </span><span class="">{meta['best_reg_name']}</span></div>
    </div>
    """, unsafe_allow_html=True)

page = st.session_state.page


# =====================================================================
# PAGE 1 : PRÉDICTION
# =====================================================================
if page == "🌱 Prédiction":
    st.title("🌱 Recommandation de culture et estimation du rendement")
    st.write("Renseignez les conditions de votre parcelle : l'application recommande la culture "
             "la plus adaptée et estime le rendement attendu (en tonnes par hectare).")

    with st.form("formulaire"):
        st.subheader("📍 Parcelle")
        c1, c2, c3 = st.columns(3)
        zone = c1.selectbox("Zone climatique", opts["zone_climatique"], index=min(2, len(opts["zone_climatique"]) - 1))
        sol = c2.selectbox("Type de sol", opts["type_sol"])
        with c3:
            altitude = champ("altitude_m", "Altitude (m)", meta, pas=10)

        st.subheader("☀️ Climat de la saison")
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

        st.subheader("🧪 Sol")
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

        st.subheader("🚜 Pratiques agricoles")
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
        st.subheader("✅ Résultat")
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
        g1.plotly_chart(fig1, width="stretch")

        fig2 = px.bar(resultat.sort_values("% du potentiel"), x="% du potentiel", y="Culture",
                      orientation="h", title="Rendement estimé par rapport au potentiel de la culture",
                      color="% du potentiel", color_continuous_scale="YlGn")
        fig2.update_layout(coloraxis_showscale=False, height=380)
        g2.plotly_chart(fig2, width="stretch")

        st.subheader("📋 Détail pour les 12 cultures")
        st.dataframe(
            resultat, width="stretch", hide_index=True,
            column_config={
                "Probabilité (%)": st.column_config.ProgressColumn("Probabilité (%)", min_value=0, max_value=100, format="%.1f"),
                "Rendement estimé (t/ha)": st.column_config.NumberColumn(format="%.2f"),
                "% du potentiel": st.column_config.ProgressColumn("% du potentiel", min_value=0, max_value=100, format="%.0f"),
            })
        st.caption("Le rendement dépend beaucoup de la culture (≈ 1 t/ha pour le pois chiche, ≈ 30 t/ha pour la "
                   "betterave) : la colonne « % du potentiel » permet de comparer les cultures entre elles.")


# =====================================================================
# PAGE 2 : EXPLORATION DES DONNÉES
# =====================================================================
elif page == "📊 Exploration des données":
    st.title("📊 Exploration des données")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Parcelles", f"{len(donnees):,}".replace(",", " "))
    k2.metric("Cultures", donnees["culture"].nunique())
    k3.metric("Zones climatiques", donnees["zone_climatique"].nunique())
    k4.metric("Rendement moyen", f"{donnees['rendement_t_ha'].mean():.1f} t/ha")

    t1, t2, t3, t4, t5 = st.tabs(["Rendement par culture", "Cultures par zone",
                                  "Climat et rendement", "Corrélations", "Données"])

    with t1:
        fig = px.box(donnees, x="culture", y="rendement_t_ha", color="culture",
                     title="Distribution du rendement (t/ha) par culture")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Rendement (t/ha)")
        st.plotly_chart(fig, width="stretch")

    with t2:
        tableau = pd.crosstab(donnees["zone_climatique"], donnees["culture_recommandee"], normalize="index") * 100
        fig = px.imshow(tableau.round(1), text_auto=".0f", aspect="auto", color_continuous_scale="Greens",
                        title="Culture recommandée selon la zone climatique (% des parcelles)")
        st.plotly_chart(fig, width="stretch")

        fig = px.histogram(donnees, x="type_sol", color="zone_climatique", barmode="group",
                           title="Répartition des types de sol par zone")
        st.plotly_chart(fig, width="stretch")

    with t3:
        colonnes = ["temp_moyenne_c", "pluviometrie_mm", "humidite_pct", "ph_sol", "azote_N_kg_ha",
                    "phosphore_P_kg_ha", "potassium_K_kg_ha", "engrais_kg_ha", "irrigation_mm"]
        c1, c2 = st.columns(2)
        variable = c1.selectbox("Variable", colonnes)
        culture = c2.selectbox("Culture", opts["culture"])
        sous = donnees[donnees["culture"] == culture]
        sous = sous.sample(min(3000, len(sous)), random_state=0)
        fig = px.scatter(sous, x=variable, y="rendement_t_ha", color="zone_climatique", opacity=0.6,
                         title=f"Rendement du/de la {culture.lower()} en fonction de {variable}")
        st.plotly_chart(fig, width="stretch")

    with t4:
        numeriques = donnees.select_dtypes("number").drop(columns=["id_parcelle", "annee"], errors="ignore")
        fig = px.imshow(numeriques.corr().round(2), text_auto=False, aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Matrice de corrélation")
        fig.update_layout(height=650)
        st.plotly_chart(fig, width="stretch")

    with t5:
        st.dataframe(donnees.head(200), width="stretch")
        st.caption("Aperçu des 200 premières lignes du jeu de données (Agricu.py).")


# =====================================================================
# PAGE 3 : PERFORMANCE DES MODÈLES
# =====================================================================
elif page == "🤖 Performance des modèles":
    st.title("🤖 Performance des modèles")
    st.write("Comparaison de plusieurs modèles sur un jeu de test (20 % des données). "
             "Le meilleur modèle de chaque tâche est utilisé dans l'application.")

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
                     title="R² sur le jeu de test", color="R2 Score", color_continuous_scale="Greens")
        fig.update_layout(coloraxis_showscale=False)
        c1.plotly_chart(fig, width="stretch")

        dff = reg_over.melt(id_vars="Model", value_vars=["Train RMSE", "Test RMSE"], var_name="Jeu", value_name="RMSE")
        fig = px.bar(dff, x="Model", y="RMSE", color="Jeu", barmode="group",
                     title="RMSE entraînement vs test (détection du surapprentissage)")
        c2.plotly_chart(fig, width="stretch")

        y_te_r, y_pr_r = meta["y_test_reg"], meta["y_pred_best_reg"]
        idx = np.random.RandomState(0).choice(len(y_te_r), min(2000, len(y_te_r)), replace=False)
        rvp = pd.DataFrame({"Réel (t/ha)": y_te_r[idx], "Prédit (t/ha)": y_pr_r[idx]})
        fig = px.scatter(rvp, x="Réel (t/ha)", y="Prédit (t/ha)", opacity=0.5, title="Rendement réel vs prédit")
        maxi = float(max(rvp["Réel (t/ha)"].max(), rvp["Prédit (t/ha)"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=maxi, y1=maxi, line=dict(color="red", dash="dash"))
        st.plotly_chart(fig, width="stretch")

    with tab2:
        st.success(f"Meilleur modèle : **{meta['best_clf_name']}**  |  "
                   f"Accuracy = {clf_df.loc[0, 'Accuracy']:.3f}  |  F1 = {clf_df.loc[0, 'F1 Score']:.3f}  |  "
                   f"CV (RF 5-fold) = {meta['cv_scores'].mean():.3f} ± {meta['cv_scores'].std():.3f}")
        st.dataframe(clf_over.round(3), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        fig = px.bar(clf_df.sort_values("F1 Score"), x="F1 Score", y="Model", orientation="h",
                     title="F1 Score sur le jeu de test", color="F1 Score", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False)
        c1.plotly_chart(fig, width="stretch")

        dff = clf_over.melt(id_vars="Model", value_vars=["Train Accuracy", "Test Accuracy"],
                            var_name="Jeu", value_name="Accuracy")
        fig = px.bar(dff, x="Model", y="Accuracy", color="Jeu", barmode="group",
                     title="Accuracy entraînement vs test (surapprentissage)")
        c2.plotly_chart(fig, width="stretch")

        y_te_c, y_pr_c = meta["y_test_clf"], meta["y_pred_best_clf"]
        cm = pd.DataFrame(confusion_matrix(y_te_c, y_pr_c), index=le.classes_, columns=le.classes_)
        fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Culture prédite", y="Culture réelle"),
                        title="Matrice de confusion du meilleur modèle")
        fig.update_layout(height=600)
        st.plotly_chart(fig, width="stretch")

        par_classe = pd.DataFrame({
            "culture": le.classes_,
            "Précision": precision_score(y_te_c, y_pr_c, average=None, zero_division=0),
            "Rappel": recall_score(y_te_c, y_pr_c, average=None, zero_division=0),
        }).melt(id_vars="culture", var_name="Mesure", value_name="Score")
        fig = px.bar(par_classe, x="culture", y="Score", color="Mesure", barmode="group",
                     title="Précision et rappel par culture")
        st.plotly_chart(fig, width="stretch")


# =====================================================================
# PAGE 4 : À PROPOS
# =====================================================================
else:
    st.title("ℹ️ À propos du projet")
    st.markdown("""
**Objectif.** Aider un agriculteur à choisir la culture la mieux adaptée à sa parcelle et à anticiper
son rendement à partir du climat, du sol et de ses pratiques agricoles.

**Deux tâches de machine learning (via `Agricu.py`)**
- **Classification** : prédire la culture recommandée parmi 12 cultures (Decision Tree, Random Forest, KNN, Logistic Regression, XGBoost, Stacking).
- **Régression** : estimer le rendement en tonnes par hectare (Linear Regression, Decision Tree, Random Forest, XGBoost, Stacking).

**Pipeline**
1. Nettoyage et exploration de `data/dataset_rendement_agricole.csv` (valeurs manquantes, doublons, formats, encodage One-Hot).
2. Normalisation (`StandardScaler`) pour les modèles linéaires / basés sur la distance.
3. Entraînement, contrôle du surapprentissage (Train vs Test + validation croisée 5-fold) et comparaison des modèles.
4. Sauvegarde des meilleurs modèles dans `models/` et déploiement dans cette interface Streamlit.

**Données.** Jeu de données **synthétique** généré à partir de règles agronomiques approximatives : il sert à
démontrer la méthode et ne remplace pas des mesures réelles.
""")
