# 📰 Fake News Detection System

A **production-ready Fake News Detection System** built using **Natural Language Processing (NLP)**, **Machine Learning**, and **Deep Learning (BERT)**.
This project detects whether a news article is **FAKE or REAL** with high accuracy and provides **interactive visualizations, explainability, and a premium UI**.

---

# 🚀 FEATURES

## 🔍 Core Features

* Fake vs Real News Classification
* Probability Confidence Score
* Real-time Prediction (Text + URL input)
* Batch Prediction (CSV Upload)

## 🧠 AI & NLP Features

* Text Preprocessing (Cleaning, Stopwords, Lemmatization)
* TF-IDF Vectorization
* Machine Learning Models:

  * Logistic Regression
  * Naive Bayes
* Deep Learning:

  * BERT (Transformers)
* Keyword Extraction

## 📊 Visualization & Analytics

* Class Distribution Graph
* Confusion Matrix
* ROC Curve
* WordCloud (Fake vs Real)
* Prediction Trends Dashboard (Plotly)

## 🧠 Explainability

* SHAP-based model explanation (feature importance)
* Suspicious word insights

## 🗄️ Database Features

* SQLite database integration
* Stores:

  * User inputs
  * Predictions
  * Confidence scores
* History dashboard

## 🌐 Real-world Capabilities

* News URL extraction
* Live prediction system
* Scalable modular architecture

## 🎨 UI Features (Streamlit)

* Premium modern UI
* Sidebar navigation with icons
* Interactive charts (Plotly)
* Gauge probability meter
* Multi-page dashboard

---

# 📁 PROJECT STRUCTURE

fake_news_detection/
│── data/
│   ├── Fake.csv
│   ├── True.csv
│
│── notebooks/
│   ├── fake_news_detection.ipynb
│
│── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── bert_model.py
│   ├── explain.py
│   ├── utils.py
│
│── models/
│   ├── model.pkl
│   ├── vectorizer.pkl
│
│── database/
│   └── history.db
│
│── logs/
│
│── config.yaml
│── app.py
│── requirements.txt
│── README.md

---

# 📂 DATASET

Dataset used:

Fake and Real News Dataset (Kaggle)

👉 Download:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

After download, place files in:

data/
│── Fake.csv
│── True.csv

---

# ⚙️ INSTALLATION

## 1️⃣ Clone Repository

git clone https://github.com/your-username/fake_news_detection.git
cd fake_news_detection

---

## 2️⃣ Create Virtual Environment

python -m venv venv

### Activate:

Windows:
venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

---

## 3️⃣ Install Dependencies

pip install -r requirements.txt

---

# 🧠 TRAIN MODEL

Run:

python src/train.py

This will generate:

models/model.pkl
models/vectorizer.pkl

---

# 🚀 RUN APPLICATION

streamlit run app.py

---

# 🖥️ APPLICATION PAGES

## 🏠 Home

* Project overview
* Features & metrics

## 🔍 Prediction

* Text input
* URL input
* Probability gauge

## 📂 Batch Prediction

* Upload CSV
* Download results

## 📊 Dashboard

* Charts & analytics
* Prediction trends

## 📜 History

* Stored predictions from database

---

# 📊 MODEL PERFORMANCE

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | ~95%     |
| Naive Bayes         | ~93%     |
| BERT                | ~97%+    |

---

# 🔥 SAMPLE OUTPUT

Input:
"Breaking news: Government announces new policy..."

Output:
Prediction: REAL
Confidence: 92%

---

# 🧠 TECH STACK

* Python
* Streamlit
* Scikit-learn
* Transformers (BERT)
* NLTK
* SHAP
* Plotly
* SQLite

---

# ⚡ PERFORMANCE OPTIMIZATION

* Use TF-IDF for fast inference
* Use DistilBERT for faster deep learning
* Reduce sequence length (128)
* Use GPU (Google Colab) for training

---

# 🛠️ FUTURE IMPROVEMENTS

* FastAPI backend
* Docker deployment
* Cloud deployment (AWS/GCP)
* Real-time news API integration
* User authentication system
* Multi-language support

---

# 🚀 DEPLOYMENT (OPTIONAL)

## Streamlit Cloud

1. Push code to GitHub
2. Connect repository
3. Deploy instantly

## Docker

docker build -t fake-news-app .
docker run -p 8501:8501 fake-news-app

---

# 🧠 INDUSTRY INSIGHTS

* Hybrid ML + DL architecture
* Modular pipeline design
* Explainable AI integration
* Production-ready structure

---

# 👨‍💻 AUTHOR

Developed by: **Santhosh S**

---

# ⭐ SUPPORT

If you like this project:

* Star ⭐ the repository
* Share with others
* Contribute improvements

---

# 📜 LICENSE

This project is open-source and available under the MIT License.
