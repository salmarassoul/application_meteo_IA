# -*- coding: utf-8 -*-
# Application Streamlit : prévision de pluie pour le lendemain (jeu WeatherAUS).
# Les modèles et les colonnes d'entrée sont produits par le notebook.
# Lancer avec : streamlit run app.py

from datetime import date
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prévision de pluie",
    page_icon="🌦️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------------------
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # exécution dans un notebook
    BASE_DIR = Path.cwd()

CLF_MODEL_PATH = BASE_DIR / "pipeline_classification_pluie.joblib"
REG_MODEL_PATH = BASE_DIR / "pipeline_regression_pluie.joblib"
COLS_PATH = BASE_DIR / "colonnes_entree.joblib"
LOCATIONS_PATH = BASE_DIR / "liste_stations.joblib"

SEUIL_PAR_DEFAUT = 0.5      # remplacer par le seuil retenu dans le notebook
REG_CIBLE_LOG = False       # True si la régression a été entraînée sur log1p(pluie)

DIRECTIONS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

STATIONS_PAR_DEFAUT = [
    "Adelaide", "Albany", "Albury", "AliceSprings", "BadgerysCreek",
    "Ballarat", "Bendigo", "Brisbane", "Cairns", "Canberra", "Cobar",
    "CoffsHarbour", "Dartmoor", "Darwin", "GoldCoast", "Hobart",
    "Katherine", "Launceston", "Melbourne", "MelbourneAirport",
    "Mildura", "Moree", "MountGambier", "MountGinini", "Newcastle",
    "Nhil", "NorahHead", "NorfolkIsland", "Nuriootpa", "PearceRAAF",
    "Penrith", "Perth", "PerthAirport", "Portland", "Richmond",
    "Sale", "SalmonGums", "Sydney", "SydneyAirport", "Townsville",
    "Tuggeranong", "Uluru", "WaggaWagga", "Walpole", "Watsonia",
    "Williamtown", "Witchcliffe", "Wollongong", "Woomera",
]

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
CSS = """
<style>
:root {
    --encre: #12304F;
    --pluie: #1976D2;
    --pluie-clair: #DCEBFA;
    --sec: #D98A00;
    --sec-clair: #FBEBCB;
    --papier: #FFFFFF;
    --ligne: #CFE0EE;
    --discret: #5B7186;
}

/* Fond de page : dégradé bleu clair */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #E3F2FD 0%, #FFFFFF 30%, #CCE7FA 100%);
}
[data-testid="stHeader"] { background: #FFFFFF; }
.block-container { padding-top: 2rem; max-width: 1180px; }

/* Barre latérale : bleu foncé, libellés blancs, champs blancs arrondis */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14436F 0%, #0E3560 100%);
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stTickBarMax"] {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border-radius: 10px !important;
    border: none !important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #12304F !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.06);
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Bouton principal : bleu arrondi */
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #1976D2 0%, #2196F3 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    min-height: 3.4rem;
    font-weight: 600;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(90deg, #1565C0 0%, #1E88E5 100%);
    color: #FFFFFF;
}

/* Contenu principal */
.entete h1 { font-size: 2.2rem; line-height: 1.15; margin: 0 0 .4rem 0; color: var(--encre); }
.entete p { color: var(--discret); margin: 0; max-width: 64ch; }

.carte {
    background: var(--papier);
    border: 1px solid var(--ligne);
    border-radius: 16px;
    padding: 1.6rem 1.7rem;
    height: 100%;
    box-shadow: 0 6px 20px rgba(25, 118, 210, 0.10);
}
.carte.pluie { border-left: 8px solid var(--pluie); }
.carte.sec   { border-left: 8px solid var(--sec); }

.verdict {
    font-weight: 700;
    font-size: 2.4rem;
    line-height: 1.1;
    margin: .2rem 0 1.1rem 0;
    color: var(--encre);
}
.sous-titre { color: var(--discret); font-size: .95rem; margin-bottom: .2rem; }

.jauge { position: relative; height: 16px; background: #E1ECF5; border-radius: 99px; margin: .6rem 0 .3rem 0; }
.jauge-remplie { height: 100%; border-radius: 99px; }
.jauge-remplie.pluie { background: linear-gradient(90deg, #1976D2, #2196F3); }
.jauge-remplie.sec   { background: var(--sec); }
.jauge-seuil {
    position: absolute; top: -5px; width: 3px; height: 26px;
    background: var(--encre); border-radius: 2px;
}
.jauge-legende { display: flex; justify-content: space-between; color: var(--discret); font-size: .85rem; }

.grand-nombre { font-weight: 700; font-size: 3.4rem; line-height: 1; color: var(--encre); }
.grand-nombre small { font-size: 1.3rem; font-weight: 500; color: var(--discret); margin-left: .3rem; }
.pastille {
    display: inline-block; padding: .25rem .8rem; border-radius: 99px;
    font-weight: 600; font-size: .9rem; margin-top: .8rem;
}
.pastille.pluie { background: var(--pluie-clair); color: var(--pluie); }
.pastille.sec   { background: var(--sec-clair); color: #7A4F0E; }

.vide {
    border: 1px dashed #9CC3E4; border-radius: 16px; padding: 2.4rem 1.8rem;
    color: var(--discret); background: rgba(255, 255, 255, 0.7);
}
.vide strong { color: var(--encre); font-size: 1.3rem; }

.note { color: var(--discret); font-size: .88rem; margin-top: 1rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
@st.cache_resource
def charger_modeles():
    clf = joblib.load(CLF_MODEL_PATH)
    reg = joblib.load(REG_MODEL_PATH)
    colonnes = joblib.load(COLS_PATH)
    return clf, reg, colonnes


st.markdown(
    """
    <div class="entete">
        <h1>Quel temps demain ?</h1>
        <p>Prototype académique basé sur le jeu de données WeatherAUS. Deux modèles
        indépendants estiment si la pluie est attendue demain et quelle quantité elle
        pourrait atteindre.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

fichiers_requis = [CLF_MODEL_PATH, REG_MODEL_PATH, COLS_PATH]
if not all(f.exists() for f in fichiers_requis):
    st.error(
        "Les modèles sont introuvables. Exécutez d'abord le notebook et placez les "
        "fichiers .joblib générés dans le même dossier que app.py."
    )
    st.stop()

try:
    clf_pipe, reg_pipe, colonnes_attendues = charger_modeles()
except Exception as erreur:
    st.error(f"Impossible de charger les modèles : {erreur}")
    st.stop()

locations = joblib.load(LOCATIONS_PATH) if LOCATIONS_PATH.exists() else STATIONS_PAR_DEFAUT

lancer = st.button("🚀 Lancer la prévision", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Saisie des observations
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Observations du jour")
date_obs = st.sidebar.date_input("Date de l'observation", value=date.today())
location = st.sidebar.selectbox(
    "Station", options=locations,
    index=locations.index("Albany") if "Albany" in locations else 0,
)

with st.sidebar.expander("Températures et précipitations", expanded=True):
    min_temp = st.number_input("Température minimale (°C)", value=12.0, step=0.5)
    max_temp = st.number_input("Température maximale (°C)", value=24.0, step=0.5)
    temp_9am = st.number_input("Température à 9 h (°C)", value=16.0, step=0.5)
    temp_3pm = st.number_input("Température à 15 h (°C)", value=22.0, step=0.5)
    rainfall = st.number_input("Pluie du jour (mm)", min_value=0.0, value=0.0, step=0.2)
    evaporation = st.number_input("Évaporation (mm)", min_value=0.0, value=4.0, step=0.2)
    sunshine = st.number_input("Ensoleillement (heures)", min_value=0.0, max_value=24.0, value=8.0, step=0.5)

with st.sidebar.expander("Vent", expanded=False):
    wind_gust_dir = st.selectbox("Direction de la rafale maximale", DIRECTIONS)
    wind_gust_speed = st.number_input("Vitesse de la rafale maximale (km/h)", min_value=0.0, value=35.0, step=1.0)
    wind_dir_9am = st.selectbox("Direction du vent à 9 h", DIRECTIONS)
    wind_dir_3pm = st.selectbox("Direction du vent à 15 h", DIRECTIONS)
    wind_speed_9am = st.number_input("Vitesse du vent à 9 h (km/h)", min_value=0.0, value=15.0, step=1.0)
    wind_speed_3pm = st.number_input("Vitesse du vent à 15 h (km/h)", min_value=0.0, value=20.0, step=1.0)

with st.sidebar.expander("Humidité, pression et nuages", expanded=False):
    humidity_9am = st.number_input("Humidité à 9 h (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
    humidity_3pm = st.number_input("Humidité à 15 h (%)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
    pressure_9am = st.number_input("Pression à 9 h (hPa)", min_value=900.0, max_value=1100.0, value=1017.0, step=0.5)
    pressure_3pm = st.number_input("Pression à 15 h (hPa)", min_value=900.0, max_value=1100.0, value=1015.0, step=0.5)
    cloud_9am = st.number_input("Nébulosité à 9 h (0 à 8 octas)", min_value=0.0, max_value=9.0, value=4.0, step=1.0)
    cloud_3pm = st.number_input("Nébulosité à 15 h (0 à 8 octas)", min_value=0.0, max_value=9.0, value=4.0, step=1.0)

with st.sidebar.expander("Réglages avancés", expanded=False):
    seuil = st.slider(
        "Seuil de décision pour la pluie", 0.05, 0.95, SEUIL_PAR_DEFAUT, 0.05,
        help="Au-dessus de ce seuil, le modèle annonce de la pluie. "
             "Le baisser permet de manquer moins de jours de pluie, au prix de plus de fausses alertes.",
    )



# ---------------------------------------------------------------------------
# Calcul
# ---------------------------------------------------------------------------
def construire_entree():
    brut = {
        "Location": location,
        "MinTemp": min_temp, "MaxTemp": max_temp,
        "Rainfall": rainfall, "Evaporation": evaporation, "Sunshine": sunshine,
        "WindGustDir": wind_gust_dir, "WindGustSpeed": wind_gust_speed,
        "WindDir9am": wind_dir_9am, "WindDir3pm": wind_dir_3pm,
        "WindSpeed9am": wind_speed_9am, "WindSpeed3pm": wind_speed_3pm,
        "Humidity9am": humidity_9am, "Humidity3pm": humidity_3pm,
        "Pressure9am": pressure_9am, "Pressure3pm": pressure_3pm,
        "Cloud9am": cloud_9am, "Cloud3pm": cloud_3pm,
        "Temp9am": temp_9am, "Temp3pm": temp_3pm,
        "RainToday": "Yes" if rainfall >= 1.0 else "No",
        # Variables de date, au cas où le notebook les a créées
        "Date": pd.Timestamp(date_obs),
        "Year": date_obs.year, "Month": date_obs.month,
        "Day": date_obs.day, "DayOfYear": date_obs.timetuple().tm_yday,
    }
    df = pd.DataFrame([brut])
    manquantes = [c for c in colonnes_attendues if c not in df.columns]
    return df.reindex(columns=list(colonnes_attendues)), manquantes


def proba_pluie(pipe, X):
    proba = pipe.predict_proba(X)[0]
    classes = list(pipe.classes_)
    for positif in (1, "Yes", True, "Oui"):
        if positif in classes:
            return float(proba[classes.index(positif)])
    return float(proba[-1])


def categorie_pluie(mm):
    if mm < 1:
        return "Négligeable"
    if mm < 5:
        return "Faible"
    if mm < 15:
        return "Modérée"
    if mm < 30:
        return "Forte"
    return "Très forte"


if lancer:
    try:
        X, manquantes = construire_entree()
        p = proba_pluie(clf_pipe, X)
        mm = float(reg_pipe.predict(X)[0])
        if REG_CIBLE_LOG:
            mm = float(np.expm1(mm))
        mm = max(mm, 0.0)
        st.session_state["resultat"] = {
            "p": p, "mm": mm, "seuil": seuil, "station": location,
            "date": date_obs, "X": X, "manquantes": manquantes,
        }
    except Exception as erreur:
        st.session_state.pop("resultat", None)
        st.error(f"La prévision a échoué : {erreur}")

# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
res = st.session_state.get("resultat")

if res is None:
    st.markdown(
        """
        <div class="vide">
            <strong>Aucune prévision pour l'instant</strong><br>
            Renseignez les observations du jour dans le menu de gauche,
            puis cliquez sur « Lancer la prévision ».
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    p, mm, seuil_utilise = res["p"], res["mm"], res["seuil"]
    pluie_attendue = p >= seuil_utilise
    theme = "pluie" if pluie_attendue else "sec"
    verdict = "Pluie attendue demain" if pluie_attendue else "Pas de pluie attendue demain"
    pct = round(p * 100)
    jour = res["date"].strftime("%d/%m/%Y")

    st.markdown(
        f"<p class='sous-titre'>Station {escape(str(res['station']))}, "
        f"observations du {jour}</p>",
        unsafe_allow_html=True,
    )

    col_gauche, col_droite = st.columns([3, 2], gap="medium")

    with col_gauche:
        st.markdown(
            f"""
            <div class="carte {theme}">
                <div class="sous-titre">Présence de pluie</div>
                <div class="verdict">{verdict}</div>
                <div>Probabilité estimée : <strong>{pct} %</strong></div>
                <div class="jauge">
                    <div class="jauge-remplie {theme}" style="width:{pct}%"></div>
                    <div class="jauge-seuil" style="left:{seuil_utilise * 100:.0f}%"></div>
                </div>
                <div class="jauge-legende">
                    <span>0 %</span>
                    <span>Seuil de décision : {seuil_utilise * 100:.0f} %</span>
                    <span>100 %</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_droite:
        categorie = categorie_pluie(mm)
        theme_q = "pluie" if mm >= 1 else "sec"
        st.markdown(
            f"""
            <div class="carte {theme_q}">
                <div class="sous-titre">Quantité de pluie estimée</div>
                <div class="grand-nombre">{mm:.1f}<small>mm</small></div>
                <span class="pastille {theme_q}">{categorie}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if pluie_attendue and mm < 1:
        st.info("Les deux modèles sont indépendants : la pluie est jugée probable, "
                "mais la quantité estimée reste inférieure à 1 mm.")
    elif (not pluie_attendue) and mm >= 1:
        st.info("Les deux modèles sont indépendants : aucune pluie n'est annoncée, "
                "mais la quantité estimée dépasse 1 mm. Interprétez ces résultats avec prudence.")

    if res["manquantes"]:
        st.warning(
            "Certaines colonnes attendues par les modèles ne sont pas saisies dans "
            "l'application et sont transmises comme valeurs manquantes : "
            + ", ".join(res["manquantes"])
        )

    with st.expander("Observations utilisées par les modèles"):
        st.dataframe(
            res["X"].T.rename(columns={0: "Valeur"}).astype(str),
            use_container_width=True,
        )

    st.markdown(
        "<p class='note'>Repères de quantité indicatifs : moins de 1 mm négligeable, "
        "1 à 5 mm faible, 5 à 15 mm modérée, 15 à 30 mm forte, plus de 30 mm très forte. "
        "Les modèles sont entraînés sur des stations australiennes (WeatherAUS) : "
        "les résultats ne constituent pas une validation sur des stations sénégalaises.</p>",
        unsafe_allow_html=True,
    )
