"""
Application Streamlit — Prédiction du niveau d'obésité
=======================================================

Cette application charge le modèle entraîné (Gradient Boosting optimisé) ainsi que
les objets de prétraitement associés (scaler, encodeurs, liste de features) issus du
notebook `obesite_ml_pipeline.ipynb`, et permet de prédire le niveau d'obésité d'un
individu à partir de ses caractéristiques et habitudes de vie.

Pour lancer l'application :
    streamlit run app.py

Arborescence attendue :
    .
    ├── app.py
    └── model_artifacts/
        ├── modele_final.joblib
        ├── scaler.joblib
        ├── encodeur_ordinal.joblib
        ├── encodeur_cible.joblib
        ├── noms_features.joblib
        └── mapping_binaire.joblib
"""

import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# Configuration générale de la page
# ============================================================
st.set_page_config(
    page_title="Prédiction du niveau d'obésité",
    page_icon="🩺",
    layout="centered",
)

DOSSIER_ARTEFACTS = "model_artifacts"

# Ordre naturel des classes, pour un affichage cohérent (du poids le plus faible au plus élevé)
ORDRE_CLASSES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

# Libellés lisibles en français pour l'affichage
LIBELLES_CLASSES = {
    "Insufficient_Weight": "Poids insuffisant",
    "Normal_Weight": "Poids normal",
    "Overweight_Level_I": "Surpoids — Niveau I",
    "Overweight_Level_II": "Surpoids — Niveau II",
    "Obesity_Type_I": "Obésité — Type I",
    "Obesity_Type_II": "Obésité — Type II",
    "Obesity_Type_III": "Obésité — Type III",
}

COULEURS_CLASSES = {
    "Insufficient_Weight": "#3498db",
    "Normal_Weight": "#2ecc71",
    "Overweight_Level_I": "#f1c40f",
    "Overweight_Level_II": "#e67e22",
    "Obesity_Type_I": "#e74c3c",
    "Obesity_Type_II": "#c0392b",
    "Obesity_Type_III": "#8e0d0d",
}


# ============================================================
# Chargement des artefacts (mis en cache pour éviter de recharger à chaque interaction)
# ============================================================
@st.cache_resource
def charger_artefacts():
    """Charge le modèle et tous les objets de prétraitement sauvegardés."""
    chemins = {
        "modele": "modele_final.joblib",
        "scaler": "scaler.joblib",
        "encodeur_ordinal": "encodeur_ordinal.joblib",
        "encodeur_cible": "encodeur_cible.joblib",
        "noms_features": "noms_features.joblib",
        "mapping_binaire": "mapping_binaire.joblib",
    }

    artefacts = {}
    for cle, nom_fichier in chemins.items():
        chemin_complet = os.path.join(DOSSIER_ARTEFACTS, nom_fichier)
        if not os.path.exists(chemin_complet):
            raise FileNotFoundError(
                f"Fichier manquant : {chemin_complet}. "
                f"Assurez-vous que le dossier '{DOSSIER_ARTEFACTS}' est bien présent "
                f"à côté de app.py."
            )
        artefacts[cle] = joblib.load(chemin_complet)

    return artefacts


try:
    artefacts = charger_artefacts()
    modele = artefacts["modele"]
    scaler = artefacts["scaler"]
    encodeur_ordinal = artefacts["encodeur_ordinal"]
    encodeur_cible = artefacts["encodeur_cible"]
    noms_features = artefacts["noms_features"]
    mapping_binaire = artefacts["mapping_binaire"]
    artefacts_charges = True
except FileNotFoundError as erreur:
    artefacts_charges = False
    st.error(str(erreur))


# ============================================================
# Fonction de prétraitement d'une observation unique
# ============================================================
def preparer_observation(reponses: dict) -> pd.DataFrame:
    """
    Transforme les réponses brutes du formulaire en un vecteur de features
    prêt pour le modèle, en respectant exactement le même pipeline d'encodage
    et de mise à l'échelle que celui utilisé lors de l'entraînement.
    """
    ligne = {}

    # Variables binaires (yes/no, Male/Female)
    for col in ["Gender", "family_history_with_overweight", "FAVC", "SMOKE", "SCC"]:
        ligne[col] = mapping_binaire[reponses[col]]

    # Variables numériques brutes
    for col in ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        ligne[col] = reponses[col]

    # Variables ordinales (CAEC, CALC) — encodées via l'OrdinalEncoder sauvegardé
    df_ordinal = pd.DataFrame([[reponses["CAEC"], reponses["CALC"]]], columns=["CAEC", "CALC"])
    valeurs_ordinales = encodeur_ordinal.transform(df_ordinal)[0]
    ligne["CAEC"] = valeurs_ordinales[0]
    ligne["CALC"] = valeurs_ordinales[1]

    # Variable nominale MTRANS — encodage one-hot manuel (cohérent avec pd.get_dummies)
    for categorie in ["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"]:
        ligne[f"MTRANS_{categorie}"] = 1 if reponses["MTRANS"] == categorie else 0

    # Construction du DataFrame dans l'ordre exact des colonnes utilisées à l'entraînement
    df_observation = pd.DataFrame([ligne])[noms_features]

    # Mise à l'échelle avec le scaler entraîné (fit uniquement sur les données d'entraînement)
    observation_scaled = scaler.transform(df_observation)

    return pd.DataFrame(observation_scaled, columns=noms_features)


def calculer_imc(poids: float, taille: float) -> float:
    return poids / (taille ** 2)


# ============================================================
# En-tête de l'application
# ============================================================
st.title("🩺 Prédiction du niveau d'obésité")
st.markdown(
    """
Cette application utilise un modèle de **Machine Learning** (Gradient Boosting, optimisé par
recherche sur grille) entraîné sur le jeu de données *Estimation of Obesity Levels* pour prédire
le niveau d'obésité d'un individu à partir de son profil et de ses habitudes de vie.
"""
)

if not artefacts_charges:
    st.stop()

st.divider()

# ============================================================
# Formulaire de saisie
# ============================================================
with st.form("formulaire_prediction"):
    st.subheader("👤 Profil de l'individu")
    col1, col2 = st.columns(2)
    with col1:
        genre = st.selectbox("Genre", ["Female", "Male"], format_func=lambda x: "Femme" if x == "Female" else "Homme")
        age = st.number_input("Âge (années)", min_value=10, max_value=100, value=25)
        taille = st.number_input("Taille (m)", min_value=1.20, max_value=2.20, value=1.70, step=0.01, format="%.2f")
    with col2:
        poids = st.number_input("Poids (kg)", min_value=30.0, max_value=250.0, value=70.0, step=0.5)
        antecedents = st.selectbox(
            "Antécédents familiaux de surpoids", ["yes", "no"],
            format_func=lambda x: "Oui" if x == "yes" else "Non",
        )

    st.subheader("🍽️ Habitudes alimentaires")
    col3, col4 = st.columns(2)
    with col3:
        favc = st.selectbox(
            "Consommation fréquente d'aliments hyper-caloriques (FAVC)", ["yes", "no"],
            format_func=lambda x: "Oui" if x == "yes" else "Non",
        )
        fcvc = st.slider("Fréquence de consommation de légumes (FCVC)", 1.0, 3.0, 2.0, step=0.1)
        ncp = st.slider("Nombre de repas principaux par jour (NCP)", 1.0, 4.0, 3.0, step=0.5)
    with col4:
        caec = st.selectbox("Grignotage entre les repas (CAEC)", ["no", "Sometimes", "Frequently", "Always"])
        calc = st.selectbox("Consommation d'alcool (CALC)", ["no", "Sometimes", "Frequently", "Always"])
        ch2o = st.slider("Consommation d'eau quotidienne (litres, CH2O)", 1.0, 3.0, 2.0, step=0.1)

    st.subheader("🏃 Mode de vie")
    col5, col6 = st.columns(2)
    with col5:
        smoke = st.selectbox("Fumeur", ["no", "yes"], format_func=lambda x: "Oui" if x == "yes" else "Non")
        scc = st.selectbox(
            "Suivi des calories consommées (SCC)", ["no", "yes"],
            format_func=lambda x: "Oui" if x == "yes" else "Non",
        )
    with col6:
        faf = st.slider("Fréquence d'activité physique (FAF, 0=aucune - 3=élevée)", 0.0, 3.0, 1.0, step=0.1)
        tue = st.slider("Temps passé sur écrans/technologies (TUE, 0-2)", 0.0, 2.0, 1.0, step=0.1)

    mtrans = st.selectbox(
        "Moyen de transport habituel",
        ["Public_Transportation", "Automobile", "Walking", "Motorbike", "Bike"],
        format_func=lambda x: {
            "Public_Transportation": "Transport en commun",
            "Automobile": "Automobile",
            "Walking": "Marche",
            "Motorbike": "Moto",
            "Bike": "Vélo",
        }[x],
    )

    bouton_predire = st.form_submit_button("🔍 Prédire le niveau d'obésité", use_container_width=True)


# ============================================================
# Prédiction et affichage des résultats
# ============================================================
if bouton_predire:
    reponses = {
        "Gender": genre,
        "Age": age,
        "Height": taille,
        "Weight": poids,
        "family_history_with_overweight": antecedents,
        "FAVC": favc,
        "FCVC": fcvc,
        "NCP": ncp,
        "CAEC": caec,
        "SMOKE": smoke,
        "CH2O": ch2o,
        "SCC": scc,
        "FAF": faf,
        "TUE": tue,
        "CALC": calc,
        "MTRANS": mtrans,
    }

    observation_preparee = preparer_observation(reponses)

    prediction_encodee = modele.predict(observation_preparee)[0]
    classe_predite = encodeur_cible.inverse_transform([prediction_encodee])[0]

    proba_disponible = hasattr(modele, "predict_proba")
    if proba_disponible:
        probabilites = modele.predict_proba(observation_preparee)[0]
        classes_modele = encodeur_cible.inverse_transform(np.arange(len(probabilites)))
        df_probas = pd.DataFrame({"Classe": classes_modele, "Probabilité": probabilites})
        df_probas["Classe"] = pd.Categorical(df_probas["Classe"], categories=ORDRE_CLASSES, ordered=True)
        df_probas = df_probas.sort_values("Classe")

    st.divider()
    st.subheader("📋 Résultat de la prédiction")

    couleur = COULEURS_CLASSES.get(classe_predite, "#333333")
    st.markdown(
        f"""
        <div style="padding: 20px; border-radius: 10px; background-color: {couleur}22;
                    border: 2px solid {couleur};">
            <h3 style="color: {couleur}; margin: 0;">
                {LIBELLES_CLASSES.get(classe_predite, classe_predite)}
            </h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    imc = calculer_imc(poids, taille)
    col_a, col_b = st.columns(2)
    col_a.metric("IMC calculé (indicatif)", f"{imc:.1f} kg/m²")
    if proba_disponible:
        confiance = probabilites[prediction_encodee]
        col_b.metric("Confiance du modèle", f"{confiance * 100:.1f} %")

    if proba_disponible:
        st.markdown("#### Répartition des probabilités par classe")
        fig = go.Figure(
            go.Bar(
                x=df_probas["Probabilité"],
                y=[LIBELLES_CLASSES[c] for c in df_probas["Classe"]],
                orientation="h",
                marker_color=[COULEURS_CLASSES[c] for c in df_probas["Classe"]],
                text=[f"{p * 100:.1f} %" for p in df_probas["Probabilité"]],
                textposition="auto",
            )
        )
        fig.update_layout(
            xaxis_title="Probabilité",
            yaxis_title="",
            xaxis_range=[0, 1],
            height=350,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "⚠️ Cette prédiction est fournie à titre indicatif et s'appuie sur un modèle statistique "
        "entraîné sur un jeu de données spécifique. Elle ne remplace en aucun cas un avis médical "
        "professionnel."
    )

st.divider()
with st.expander("ℹ️ À propos du modèle"):
    st.markdown(
        f"""
- **Modèle utilisé** : `{type(modele).__name__}` (optimisé par recherche sur grille)
- **Variables d'entrée** : {len(noms_features)} variables (profil, habitudes alimentaires, mode de vie)
- **Classes prédites** : {len(encodeur_cible.classes_)} niveaux d'obésité
- **Source du pipeline** : notebook `obesite_ml_pipeline.ipynb`
"""
    )
