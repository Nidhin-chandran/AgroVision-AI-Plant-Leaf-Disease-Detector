import streamlit as st
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from keras.applications.inception_resnet_v2 import preprocess_input
import google.generativeai as genai
from dotenv import load_dotenv

MODEL_PATH = "Best_model (2).keras"   
CLASSES = ["Healthy", "Bacterial Spot", "Early Blight", "Late Blight"]

# ---------------- LOAD API KEY ----------------
load_dotenv("key.env")  
API_KEY = os.getenv("GOOGLE_API_KEY")

if API_KEY:
    genai.configure(api_key=API_KEY, transport="rest")  # 'rest' avoids gRPC connection errors

# ---------------- LOAD MODEL (cached so it loads only once) ----------------
@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

model = get_model()

# ---------------- HELPER FUNCTIONS ----------------
def predict_disease(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    prediction = model.predict(img)
    index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100
    return CLASSES[index], confidence

def get_advice(disease_name):
    prompt = f"""
You are an expert plant healthcare assistant.

A plant disease detection model identified:

Disease: {disease_name}

Please provide:
1. What is this disease?
2. What causes it?
3. Symptoms of the disease.
4. Organic and chemical treatment options.
5. Recommended fertilizers or nutrients.
6. Prevention tips.

Explain in simple language for farmers.
"""
    llm = genai.GenerativeModel("gemini-2.5-flash")
    response = llm.generate_content(prompt)
    return response.text

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="AgroVision AI", page_icon="🌿")
st.title("🌿 AgroVision AI — Plant Leaf Disease Detector")
st.write("Upload a photo of a plant leaf to detect the disease and get treatment advice.")

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # save uploaded file temporarily so cv2 can read it
    temp_path = "temp_leaf.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(uploaded_file, caption="Uploaded Leaf", use_column_width=True)

    with st.spinner("Analyzing leaf..."):
        disease_name, confidence = predict_disease(temp_path)

    st.success(f"**Detected Disease:** {disease_name}  ({confidence:.1f}% confidence)")

    if not API_KEY:
        st.warning("No Gemini API key found. Add 'Gemini_key=YOUR_KEY' to a key.env file to get treatment advice.")
    else:
        with st.spinner("Getting advice from Gemini..."):
            try:
                advice = get_advice(disease_name)
                st.subheader("📋 Diagnosis & Treatment Advice")
                st.markdown(advice)
            except Exception as e:
                st.error(f"Could not get advice from Gemini: {e}")

    os.remove(temp_path)


