import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Memuat model dan scaler
with open('knn_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

st.title("Aplikasi Klasifikasi Bunga Iris")
st.write("Masukkan ukuran sepal dan petal untuk memprediksi spesies bunga Iris.")

# Membuat input form untuk fitur
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

if st.button("Prediksi"):
    # Menyusun data input
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Melakukan normalisasi data input menggunakan scaler yang telah dimuat
    input_scaled = scaler.transform(input_data)
    
    # Melakukan prediksi
    prediction = model.predict(input_scaled)[0]
    
    st.success(f"Hasil Prediksi Spesies Bunga Iris: **{prediction}**")
