"""
Email Spam Classifier - Streamlit Web Application
"""

import streamlit as st
import pickle
import sqlite3
import re
import string
import os
from datetime import datetime

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main { background-color: #f0f2f6; }
    .stTextArea textarea { font-size: 16px; }
    .spam-box {
        background-color: #ffe4e4;
        border-left: 6px solid #e53935;
        padding: 16px 20px;
        border-radius: 8px;
        font-size: 20px;
        font-weight: bold;
        color: #c62828;
    }
    .ham-box {
        background-color: #e4f9e4;
        border-left: 6px solid #43a047;
        padding: 16px 20px;
        border-radius: 8px;
        font-size: 20px;
        font-weight: bold;
        color: #2e7d32;
    }
    .info-card {
        background-color: #ffffff;
        padding: 16px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Database ─────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS EMAIL (
            Email_ID   INTEGER PRIMARY KEY AUTOINCREMENT,
            Email_Text TEXT NOT NULL,
            Result     TEXT NOT NULL,
            Date       TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()


def save_to_db(email_text, result):
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute(
        "INSERT INTO EMAIL (Email_Text, Result, Date) VALUES (?, ?, ?)",
        (email_text, result, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def fetch_history():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute("SELECT Email_ID, Email_Text, Result, Date FROM EMAIL ORDER BY Email_ID DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    return rows


# ─── Text Preprocessing ──────────────────────────────────────────────────────

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── Load Model ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    if not os.path.exists('model/spam_model.pkl'):
        st.error("⚠️ Model not found! Please run `python train_model.py` first.")
        st.stop()
    with open('model/spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


# ─── App UI ──────────────────────────────────────────────────────────────────

init_db()
model, vectorizer = load_model()

st.title("📧 Email Spam Classifier")
st.markdown("**Powered by Naive Bayes + TF-IDF | Built with Python & Streamlit**")
st.markdown("---")

# Input Section
st.subheader("📝 Enter Email Content")
email_input = st.text_area(
    label="",
    placeholder="Paste your email text here...\n\nExample: Congratulations! You have won ₹50,000. Click here to claim your prize.",
    height=180
)

col1, col2 = st.columns([1, 3])

with col1:
    classify_btn = st.button("🔍 Classify", use_container_width=True)

with col2:
    clear_btn = st.button("🗑️ Clear", use_container_width=True)

# Prediction
if classify_btn:
    if email_input.strip() == "":
        st.warning("⚠️ Please enter some email text before classifying.")
    else:
        clean = preprocess_text(email_input)
        vec   = vectorizer.transform([clean])
        pred  = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]

        result_label = "SPAM" if pred == 1 else "NOT SPAM (Ham)"
        confidence   = proba[pred] * 100

        st.markdown("### 🎯 Prediction Result")

        if pred == 1:
            st.markdown(f'<div class="spam-box">🚫 Prediction: {result_label}<br><small>Confidence: {confidence:.1f}%</small></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ham-box">✅ Prediction: {result_label}<br><small>Confidence: {confidence:.1f}%</small></div>', unsafe_allow_html=True)

        # Save to DB
        save_to_db(email_input[:300], result_label)
        st.success("✔️ Result saved to database.")

st.markdown("---")

# History Section
st.subheader("🗃️ Recent Predictions (Database)")
history = fetch_history()

if history:
    for row in history:
        email_id, text, result, date = row
        icon = "🚫" if result == "SPAM" else "✅"
        with st.expander(f"{icon} [{date}]  →  **{result}**"):
            st.markdown(f'<div class="info-card">{text[:200]}{"..." if len(text) > 200 else ""}</div>', unsafe_allow_html=True)
else:
    st.info("No predictions yet. Classify an email to get started!")

# Sidebar
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    **Email Spam Classifier**
    
    - **Algorithm:** Naive Bayes
    - **Features:** TF-IDF Vectorization
    - **Frontend:** Streamlit
    - **Backend:** Python / Scikit-learn
    - **Database:** SQLite
    
    ---
    
    **How It Works:**
    1. Enter email text
    2. Text is preprocessed
    3. TF-IDF converts text to numbers
    4. Naive Bayes predicts spam/ham
    5. Result is stored in DB
    
    ---
    👨‍💻 *AI & Data Science — Year 1*
    """)
