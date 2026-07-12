"""
Email Spam Classifier - Model Training Script
Trains a Naive Bayes model using TF-IDF features
"""

import pandas as pd
import pickle
import os
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ─── Text Preprocessing ──────────────────────────────────────────────────────

def preprocess_text(text):
    """Clean and normalize email text."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)          # Remove URLs
    text = re.sub(r'\d+', '', text)                      # Remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()             # Remove extra spaces
    return text


# ─── Load Dataset ─────────────────────────────────────────────────────────────

def load_data(path='dataset/spam.csv'):
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    df['clean_text'] = df['text'].apply(preprocess_text)
    print(f"Dataset loaded: {len(df)} records  |  Spam: {df['label'].sum()}  |  Ham: {(df['label']==0).sum()}")
    return df


# ─── Train ────────────────────────────────────────────────────────────────────

def train(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )

    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return model, vectorizer


# ─── Save ─────────────────────────────────────────────────────────────────────

def save_model(model, vectorizer, model_dir='model'):
    os.makedirs(model_dir, exist_ok=True)
    with open(f'{model_dir}/spam_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'{model_dir}/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("\nModel saved to model/spam_model.pkl")
    print("Vectorizer saved to model/vectorizer.pkl")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    df = load_data()
    model, vectorizer = train(df)
    save_model(model, vectorizer)
    print("\nTraining complete! Run app.py to start the web app.")
