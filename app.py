import streamlit as st
import pandas as pd
import joblib
import re
import string

# -------------------------
# Load the trained model
# -------------------------
model = joblib.load("fake_news_pipeline.joblib")

# -------------------------
# Text cleaning function
# -------------------------
def clean_text(text):
    if not isinstance(text, str):
        text = ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\[.*?\]|\(.*?\)|\<.*?\>', ' ', text)
    text = re.sub(f'[{re.escape(string.punctuation)}0-9]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("📰 Fake News Detection App")
st.write("Enter news text or upload a CSV to check for fake news.")

# Text input
user_input = st.text_area("Enter News Text:")

if st.button("Predict for Single Text"):
    if user_input.strip():
        cleaned = clean_text(user_input)
        prediction = model.predict([cleaned])[0]
        label = "Fake" if prediction == 1 else "True"
        st.success(f"Prediction: **{label}**")
    else:
        st.warning("Please enter some text.")

# File upload
uploaded_file = st.file_uploader("Upload CSV file with a 'text' column", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, encoding_errors="ignore")
    if 'text' in df.columns:
        df['cleaned'] = df['text'].apply(clean_text)
        df['prediction'] = model.predict(df['cleaned'])
        df['prediction'] = df['prediction'].map({1: "Fake", 0: "True"})
        st.dataframe(df[['text', 'prediction']])
        
        # Option to download results
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Results CSV", csv, "predictions.csv", "text/csv")
    else:
        st.error("CSV must have a 'text' column.")
