# 📧 Email Spam Classifier Using Machine Learning

A machine learning web application that classifies emails as **Spam** or **Not Spam (Ham)** using Naive Bayes and TF-IDF.

---

## 🛠 Tech Stack

| Layer      | Technology               |
|------------|--------------------------|
| Frontend   | Streamlit, HTML, CSS     |
| Backend    | Python, Scikit-learn     |
| ML Model   | Naive Bayes + TF-IDF     |
| Database   | SQLite                   |

---

## 📂 Project Structure

```
Email-Spam-Classifier/
│
├── dataset/
│   └── spam.csv          ← Training data
├── model/
│   ├── spam_model.pkl    ← Trained model (auto-generated)
│   └── vectorizer.pkl    ← TF-IDF vectorizer (auto-generated)
├── app.py                ← Streamlit web application
├── train_model.py        ← Model training script
├── requirements.txt      ← Python dependencies
├── database.db           ← SQLite database (auto-generated)
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```

### Step 3 — Launch the web app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## ⚙️ How It Works

1. Email text is entered by the user
2. Text is **preprocessed** (lowercase, remove URLs, punctuation, numbers)
3. **TF-IDF Vectorizer** converts text to numerical features
4. **Naive Bayes** classifier predicts Spam or Ham
5. Prediction is stored in the **SQLite database**

---

## 🧪 Example

**Input:**
```
Congratulations! You have won ₹50,000. Click here to claim your prize.
```

**Output:**
```
🚫 Prediction: SPAM  (Confidence: 97.3%)
```

---

## 🗃 Database Schema

**Table: EMAIL**

| Column     | Type    | Description              |
|------------|---------|--------------------------|
| Email_ID   | INTEGER | Auto-increment primary key |
| Email_Text | TEXT    | Input email content      |
| Result     | TEXT    | SPAM or NOT SPAM (Ham)   |
| Date       | TEXT    | Prediction timestamp     |

---

## 🚀 Future Enhancements

- Real-time email filtering
- Phishing email detection
- Deep learning integration (LSTM, BERT)
- Web application deployment (Heroku / AWS)

---

👨‍💻 **Author:** First-Year Artificial Intelligence and Data Science Student
