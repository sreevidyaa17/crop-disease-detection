import streamlit as st
from src.predict import predict

st.title("🌱 Crop Disease Detection")

uploaded_file = st.file_uploader("Upload a leaf image")

if uploaded_file:
    with open("temp.jpeg", "wb") as f:
        f.write(uploaded_file.getbuffer())

    label, confidence = predict("temp.jpeg")

    st.image(uploaded_file)

    st.success(f"Prediction: {label}")
    st.info(f"Confidence: {round(confidence*100,2)}%")

    if label == "RedRot":
        st.write("💡 Solution: Remove infected plants and apply fungicide")

    elif label == "Rust":
        st.write("💡 Solution: Use resistant varieties and fungicides")

    elif label == "Mosaic": 
        st.write("💡 Solution: Control aphids and remove infected plants")

    elif label == "Yellow": 
        st.write("💡 Solution: Improve soil nutrients and irrigation")

    elif label == "Healthy":
        st.write("✅ Plant is healthy. No action needed")