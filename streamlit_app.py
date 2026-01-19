import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

# Set page configuration
st.set_page_config(page_title="Accident Prediction System", layout="wide")

st.title("Accident Prediction System (Inference Only)")



# Hardcoded Mappings based on directly import model
# Weather: ['clear', 'rain', 'fog', 'snow']
WEATHER_MAPPING = {
    'clear': 0,
    'fog': 1,
    'rain': 2,
    'snow': 3
}

# Road: ['dry', 'wet', 'icy']
ROAD_MAPPING = {
    'dry': 0,
    'icy': 1,
    'wet': 2
}

# --- Load Model ---
st.write("Loading model...")
if os.path.exists("model_pipeline.pkl"):
    with open("model_pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
else:
    st.error("Model file not found. Please ensure 'model_pipeline.pkl' is in the same directory.")
    pipeline = None

if pipeline:
    st.success("Model loaded successfully!")
    
    # --- Prediction Form ---
    st.subheader("Make a Prediction")
    
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            speed = st.number_input("Speed", min_value=0.0, value=60.0)
            num_objects = st.number_input("Num Objects", min_value=0, value=1)
        with c2:
            closest_dist = st.number_input("Closest Distance", min_value=0.0, value=20.0)
            num_car = st.number_input("Num Cars", min_value=0, value=1)
        with c3:
            hour = st.number_input("Hour (0-24)", min_value=0, max_value=24, value=12)
        
        c4, c5 = st.columns(2)
        with c4:
            weather = st.selectbox("Weather", list(WEATHER_MAPPING.keys()))
        with c5:
            road = st.selectbox("Road Condition", list(ROAD_MAPPING.keys()))
            
        submit = st.form_submit_button("Predict")
        
    if submit:
        try:
            # Encode inputs manually
            w_encoded = WEATHER_MAPPING[weather]
            r_encoded = ROAD_MAPPING[road]
            
            # Create DataFrame with same column structure as training
            input_data = pd.DataFrame([[speed, num_objects, closest_dist, num_car, hour, w_encoded, r_encoded]],
                                      columns=['speed', 'num_objects', 'closest_dist', 'num_car', 'hour', 'weather', 'road'])
            
            # Predict
            prediction = pipeline.predict(input_data)
            
            res = "Accident Likely" if prediction[0] == 1 else "No Accident Likely"
            color = "red" if prediction[0] == 1 else "green"
            st.markdown(f"### Prediction: :{color}[{res}]")
            
        except Exception as e:
            st.error(f"Error during prediction: {e}")

else:
    st.warning("Could not load model. Please check that 'model_pipeline.pkl' is present.")
