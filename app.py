import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Tyre Stability AI Predictor",
    page_icon="🛞",
    layout="wide"
)

# --- CUSTOM STYLING ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    div.stButton > button:first-child {
        background-color: #007BFF; color: white; width: 100%; height: 3em; border-radius: 8px; font-weight: bold; border: none;
    }
    div.stButton > button:hover { background-color: #0056b3; border: none; }
    </style>
    """, unsafe_allow_html=True)

# --- CACHED MODEL TRAINING (Logic from your Notebook) ---
@st.cache_resource
def load_and_train_model():
    # Load Data
    df = pd.read_csv("vehicle_tyre_stability_dataset_multi_class.csv")
    
    # Preprocessing
    df['new_rim'] = df['new_rim'].fillna(df['new_rim'].mode()[0])
    df['speed_rating_diff'] = df['speed_rating_diff'].fillna(df['speed_rating_diff'].mode()[0])
    
    categorical_cols = ['vehicle_type', 'brand', 'model']
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    features = ['vehicle_type', 'brand', 'model', 'vehicle_weight', 'wheelbase', 
                'oem_width', 'oem_aspect', 'oem_rim', 'oem_load_index', 
                'oem_speed_rating', 'new_width', 'new_aspect', 'new_rim', 
                'new_load_index', 'new_speed_rating', 'diameter_diff_percent', 
                'width_diff_mm', 'load_index_diff', 'speed_rating_diff']
    
    X = df[features]
    y = df['stability']
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    return rf, encoders, features, df

# Initialize application assets
model, encoders, feature_names, original_df = load_and_train_model()

# --- HEADER ---
st.title("🛞 Tyre Stability Prediction System")
st.markdown("---")

# --- INPUT SECTION ---
with st.container():
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🚗 Vehicle Context")
        v_type = st.selectbox("Vehicle Type", encoders['vehicle_type'].classes_)
        brand = st.selectbox("Brand", encoders['brand'].classes_)
        model_name = st.selectbox("Model", encoders['model'].classes_)
        weight = st.number_input("Vehicle Weight (kg)", value=1200)
        wheelbase = st.number_input("Wheelbase (mm)", value=2600)

    with col2:
        st.subheader("⚙️ OEM (Original) Specs")
        oem_w = st.number_input("OEM Width", value=185)
        oem_a = st.number_input("OEM Aspect Ratio", value=65)
        oem_r = st.number_input("OEM Rim Size", value=15)
        oem_li = st.number_input("OEM Load Index", value=88)
        oem_sr = st.number_input("OEM Speed Rating", value=190)

    with col3:
        st.subheader("🆕 New Tyre Specs")
        new_w = st.number_input("New Width", value=195)
        new_a = st.number_input("New Aspect Ratio", value=60)
        new_r = st.number_input("New Rim Size", value=15.0)
        new_li = st.number_input("New Load Index", value=91)
        new_sr = st.number_input("New Speed Rating", value=210)

# --- CALCULATED METRICS ---
st.markdown("### 📊 Calculated Differences")
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    diam_diff = st.number_input("Diameter Diff %", value=0.0, help="Ideally keep between -3% and +3%")
with m_col2:
    width_diff = st.number_input("Width Diff (mm)", value=10.0)
with m_col3:
    load_diff = st.number_input("Load Index Diff", value=3)
with m_col4:
    speed_diff = st.number_input("Speed Rating Diff", value=20.0)

# --- PREDICTION LOGIC ---
# Mapping user inputs back to encoded values
input_map = {
    'vehicle_type': encoders['vehicle_type'].transform([v_type])[0],
    'brand': encoders['brand'].transform([brand])[0],
    'model': encoders['model'].transform([model_name])[0],
    'vehicle_weight': weight, 'wheelbase': wheelbase,
    'oem_width': oem_w, 'oem_aspect': oem_a, 'oem_rim': oem_r, 'oem_load_index': oem_li, 'oem_speed_rating': oem_sr,
    'new_width': new_w, 'new_aspect': new_a, 'new_rim': new_r, 'new_load_index': new_li, 'new_speed_rating': new_sr,
    'diameter_diff_percent': diam_diff, 'width_diff_mm': width_diff, 'load_index_diff': load_diff, 'speed_rating_diff': speed_diff
}

# Ensure correct feature order
final_features = np.array([input_map[f] for f in feature_names]).reshape(1, -1)

st.markdown("---")
if st.button("RUN STABILITY ANALYSIS"):
    prediction = model.predict(final_features)
    probability = model.predict_proba(final_features)
    confidence = np.max(probability) * 100

    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        if prediction[0] == 1:
            st.success("## Result: STABLE ✅")
            st.balloons()
        else:
            st.error("## Result: UNSTABLE ⚠️")
            st.warning("Recommendation: The current configuration significantly deviates from safety standards. Check diameter difference and load index.")

    with res_col2:
        st.metric("AI Confidence", f"{confidence:.2f}%")
        st.progress(int(confidence))

st.sidebar.markdown("""
### Quick Guide

- **Stable (1):** Configuration is safe.
- **Unstable (0):** High risk of handling issues.
- **Diameter Diff:** Keep within ±3% for safety.
""")