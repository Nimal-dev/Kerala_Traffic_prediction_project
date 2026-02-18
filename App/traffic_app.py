import streamlit as st
import pandas as pd
import joblib
import datetime
import numpy as np

@st.cache_resource
def load_data():
    try:
        model = joblib.load('traffic_model.pkl')
        le_district = joblib.load('le_district.pkl')
        le_junction = joblib.load('le_junction.pkl')
        le_weather = joblib.load('le_weather.pkl')
        le_event = joblib.load('le_event.pkl')

        df = pd.read_csv('kerala_districts_traffic.csv', usecols=['District', 'Junction'])
        district_junction_map = df.drop_duplicates().groupby('District')['Junction'].apply(list).to_dict()
        
        return model, le_district, le_junction, le_weather, le_event, district_junction_map
    except FileNotFoundError:
        st.error("Error: Model or Encoder files not found. Please make sure .pkl files are in the same folder.")
        return None, None, None, None, None, None

model, le_district, le_junction, le_weather, le_event, district_junction_map = load_data()

if model is not None:
    # --- UI Design ---
    st.title("Traffic Predictor")
    st.write("Enter the details below to predict traffic.")
    col1, col2 = st.columns(2)
    with col1:
        date_input = st.date_input("Select Date", datetime.date.today())
    with col2:
        time_input = st.time_input("Select Time", datetime.time(12, 0))
    dt = datetime.datetime.combine(date_input, time_input)
    districts = sorted(district_junction_map.keys())
    selected_district = st.selectbox("Select District", districts)
    if selected_district:
        available_junctions = sorted(district_junction_map[selected_district])
        selected_junction = st.selectbox("Select Junction", available_junctions)
    else:
        selected_junction = st.selectbox("Select Junction", [])
    col3, col4 = st.columns(2)
    with col3:
        weather_options = le_weather.classes_
        selected_weather = st.selectbox("Weather Condition", weather_options)
    
    with col4:
        event_options = list(le_event.classes_)
        if 'None' not in event_options:
             event_options.append('None')
        selected_event = st.selectbox("Event (if any)", event_options, index=event_options.index('None') if 'None' in event_options else 0)

    col5, col6 = st.columns(2)
    with col5:
        is_holiday = st.checkbox("Holiday")
    with col6:
        is_weekend = st.checkbox("Weekend")

    if st.button("Predict Traffic"):
        hour = dt.hour
        day_of_week = dt.weekday() # 0=Monday, 6=Sunday
        month = dt.month
        
        try:
            district_enc = le_district.transform([selected_district])[0]
            junction_enc = le_junction.transform([selected_junction])[0]
            weather_enc = le_weather.transform([selected_weather])[0]
            event_enc = le_event.transform([selected_event])[0]
            input_data = pd.DataFrame({
                'Hour': [hour],
                'DayOfWeek': [day_of_week],
                'Month': [month],
                'District_Enc': [district_enc],
                'Junction_Enc': [junction_enc],
                'Weather_Enc': [weather_enc],
                'Is_Holiday': [1 if is_holiday else 0],
                'Is_Weekend': [1 if is_weekend else 0],
                'Event_Enc': [event_enc]
            })
            prediction = model.predict(input_data)
            predicted_vehicles = int(prediction[0])
            st.success(f"Predicted Traffic Volume: {predicted_vehicles} vehicles")
            if predicted_vehicles > 1500:
                st.warning("High Traffic Expected! 🚗🚗🚗")
            elif predicted_vehicles > 500:
                st.info("Moderate Traffic. 🚗🚗")
            else:
                st.success("Low Traffic. 🚗")
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.write("Please check if the selected inputs are valid for the model.")
