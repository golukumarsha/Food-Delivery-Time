import streamlit as st
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🚴 Delivery Time Predictor",
    page_icon="🚴",
    layout="centered",
)

# ── Chamkile (Golden/Amber) CSS Theme ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=DM+Sans:wght@400;500&display=swap');

/* Root palette — chamkile gold */
:root {
    --gold-bright : #FFD700;
    --gold-main   : #F5A623;
    --gold-deep   : #C07D10;
    --gold-glow   : #FFE066;
    --amber-dark  : #3D2600;
    --bg-dark     : #1A1200;
    --bg-card     : #261A00;
    --text-light  : #FFF8E7;
    --text-muted  : #C9A84C;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-dark) !important;
    color: var(--text-light) !important;
}

/* Hero header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero h1 {
    font-family: 'Sora', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #FFD700 0%, #F5A623 50%, #FFE066 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: .3rem;
    letter-spacing: -1px;
    text-shadow: none;
}
.hero p {
    color: var(--text-muted);
    font-size: 1.05rem;
    font-weight: 400;
    margin-top: 0;
}

/* Section labels */
.section-label {
    font-family: 'Sora', sans-serif;
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--gold-main);
    margin-bottom: .4rem;
    margin-top: 1.6rem;
}

/* Cards wrapping groups of controls */
.card {
    background: var(--bg-card);
    border: 1px solid #3D2E00;
    border-radius: 16px;
    padding: 1.4rem 1.6rem 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 24px rgba(245,166,35,.08);
}

/* Override Streamlit slider accent */
div[data-baseweb="slider"] div[role="slider"] {
    background: var(--gold-main) !important;
    border-color: var(--gold-bright) !important;
}
div[data-baseweb="slider"] [data-testid="stThumbValue"] {
    color: var(--amber-dark) !important;
    background: var(--gold-bright) !important;
    border-radius: 6px;
    padding: 2px 6px;
    font-weight: 700;
    font-size: .8rem;
}

/* Selectbox */
div[data-baseweb="select"] > div {
    background-color: #2E1E00 !important;
    border-color: #6B4A00 !important;
    color: var(--text-light) !important;
    border-radius: 10px !important;
}

/* Number input */
input[type="number"] {
    background: #2E1E00 !important;
    border: 1px solid #6B4A00 !important;
    color: var(--text-light) !important;
    border-radius: 10px !important;
}

/* Predict button */
div.stButton > button {
    width: 100%;
    padding: 1rem 2rem;
    font-family: 'Sora', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: .5px;
    background: linear-gradient(135deg, #FFD700 0%, #F5A623 100%) !important;
    color: var(--amber-dark) !important;
    border: none !important;
    border-radius: 14px !important;
    cursor: pointer;
    transition: transform .15s ease, box-shadow .15s ease;
    box-shadow: 0 4px 20px rgba(245,166,35,.45) !important;
    margin-top: .8rem;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(245,166,35,.65) !important;
}

/* Result box */
.result-box {
    background: linear-gradient(135deg, #3D2600 0%, #261A00 100%);
    border: 2px solid var(--gold-main);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.4rem;
    box-shadow: 0 0 40px rgba(245,166,35,.25);
    animation: popIn .4s cubic-bezier(.34,1.56,.64,1);
}
.result-box .label {
    font-family: 'Sora', sans-serif;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: .4rem;
}
.result-box .value {
    font-family: 'Sora', sans-serif;
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1;
    background: linear-gradient(135deg, #FFD700 0%, #F5A623 60%, #FFE066 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.result-box .unit {
    font-size: 1.2rem;
    color: var(--text-muted);
    font-weight: 500;
    margin-top: .2rem;
}

/* Badges */
.badge-row {
    display: flex;
    gap: .6rem;
    flex-wrap: wrap;
    margin-top: .8rem;
    justify-content: center;
}
.badge {
    background: #3D2E00;
    border: 1px solid #6B4A00;
    border-radius: 999px;
    padding: .3rem .9rem;
    font-size: .78rem;
    font-weight: 600;
    color: var(--gold-glow);
}

/* Divider */
hr {
    border: none;
    border-top: 1px solid #3D2E00;
    margin: 1.5rem 0;
}

/* Streamlit label overrides */
label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: #D4A845 !important;
    font-weight: 500 !important;
    font-size: .9rem !important;
}

/* Radio buttons */
div[role="radiogroup"] label {
    color: var(--text-light) !important;
}

@keyframes popIn {
    0%   { transform: scale(.85); opacity: 0; }
    100% { transform: scale(1);   opacity: 1; }
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────


@st.cache_resource
def load_model():
    return joblib.load("rf_model.pkl")


model = load_model()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🚴 Delivery Time AI</h1>
  <p>Predict your food delivery time with machine learning</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Inputs ────────────────────────────────────────────────────────────────────

# — Route & Prep —
st.markdown('<div class="section-label">📍 Route & Order</div>',
            unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    distance = st.slider("Distance (km)", min_value=0.5,
                         max_value=30.0, value=8.0, step=0.5)
with col2:
    prep_time = st.slider("Preparation Time (min)",
                          min_value=1, max_value=60, value=15, step=1)

st.markdown('</div>', unsafe_allow_html=True)

# — Courier —
st.markdown('<div class="section-label">🧑‍💼 Courier</div>',
            unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    experience = st.slider("Courier Experience (yrs)",
                           min_value=0.0, max_value=10.0, value=2.0, step=0.5)
with col4:
    vehicle = st.selectbox("Vehicle Type", ["Bike", "Scooter", "Car"])

st.markdown('</div>', unsafe_allow_html=True)

# — Conditions —
st.markdown('<div class="section-label">🌦️ Conditions</div>',
            unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)

col5, col6, col7 = st.columns(3)
with col5:
    weather = st.selectbox(
        "Weather", ["Clear", "Foggy", "Rainy", "Snowy", "Windy"])
with col6:
    traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
with col7:
    time_of_day = st.selectbox(
        "Time of Day", ["Morning", "Afternoon", "Evening", "Night"])

st.markdown('</div>', unsafe_allow_html=True)

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("⚡ Predict Delivery Time"):

    # Build feature vector matching training features:
    # ['Distance_km', 'Preparation_Time_min', 'Courier_Experience_yrs',
    #  'Weather_Clear', 'Weather_Foggy', 'Weather_Rainy', 'Weather_Snowy', 'Weather_Windy',
    #  'Traffic_Level_High', 'Traffic_Level_Low', 'Traffic_Level_Medium',
    #  'Time_of_Day_Afternoon', 'Time_of_Day_Evening', 'Time_of_Day_Morning', 'Time_of_Day_Night',
    #  'Vehicle_Type_Bike', 'Vehicle_Type_Car', 'Vehicle_Type_Scooter']

    features = {
        "Distance_km":            distance,
        "Preparation_Time_min":   prep_time,
        "Courier_Experience_yrs": experience,
        "Weather_Clear":          int(weather == "Clear"),
        "Weather_Foggy":          int(weather == "Foggy"),
        "Weather_Rainy":          int(weather == "Rainy"),
        "Weather_Snowy":          int(weather == "Snowy"),
        "Weather_Windy":          int(weather == "Windy"),
        "Traffic_Level_High":     int(traffic == "High"),
        "Traffic_Level_Low":      int(traffic == "Low"),
        "Traffic_Level_Medium":   int(traffic == "Medium"),
        "Time_of_Day_Afternoon":  int(time_of_day == "Afternoon"),
        "Time_of_Day_Evening":    int(time_of_day == "Evening"),
        "Time_of_Day_Morning":    int(time_of_day == "Morning"),
        "Time_of_Day_Night":      int(time_of_day == "Night"),
        "Vehicle_Type_Bike":      int(vehicle == "Bike"),
        "Vehicle_Type_Car":       int(vehicle == "Car"),
        "Vehicle_Type_Scooter":   int(vehicle == "Scooter"),
    }

    X = np.array(list(features.values())).reshape(1, -1)
    prediction = model.predict(X)[0]
    pred_rounded = round(float(prediction), 1)

    # Emoji based on time
    if pred_rounded < 20:
        emoji = "⚡"
        speed_label = "Lightning Fast"
    elif pred_rounded < 35:
        emoji = "🚀"
        speed_label = "On Time"
    elif pred_rounded < 50:
        emoji = "🛵"
        speed_label = "Normal"
    else:
        emoji = "🐢"
        speed_label = "Slow"

    st.markdown(f"""
    <div class="result-box">
        <div class="label">Estimated Delivery Time</div>
        <div class="value">{emoji} {pred_rounded}</div>
        <div class="unit">minutes</div>
        <div class="badge-row">
            <span class="badge">📍 {distance} km</span>
            <span class="badge">🌦️ {weather}</span>
            <span class="badge">🚦 {traffic} Traffic</span>
            <span class="badge">🕐 {time_of_day}</span>
            <span class="badge">🚗 {vehicle}</span>
            <span class="badge">⏱️ {speed_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#6B4A00; font-size:.78rem; padding-bottom:1rem;">
    Powered by Random Forest · 100 estimators · chamkile ✨
</div>
""", unsafe_allow_html=True)
