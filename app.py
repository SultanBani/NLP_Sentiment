import streamlit as st
import joblib
import re

# Load model dan vectorizer
model = joblib.load('sentiment_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# UI Streamlit
st.set_page_config(page_title="Review AI Analyzer", page_icon="📝")

st.title("📝 ChatGPT Review Analyzer")
st.write("Aplikasi ini mendeteksi sentimen ulasan menggunakan NLP (Naive Bayes).")

user_input = st.text_area("Masukkan ulasan pelanggan (Bahasa Inggris):", "")

if st.button("Cek Sentimen"):
    if user_input:
        cleaned = clean_text(user_input)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == 'Positive':
            st.success(f"Hasil: **{prediction}** 😊")
        else:
            st.error(f"Hasil: **{prediction}** 😡")
    else:
        st.warning("Mohon isi teks terlebih dahulu.")
