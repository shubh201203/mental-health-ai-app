# 🧠 AI-Powered Mental Health Detection Using NLP & Machine Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mental-health-ai-app-ldakmvakivnws7llfcaajf.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An academic Natural Language Processing (NLP) and Machine Learning project designed to classify unstructured text into sentiment and emotional expressions across project-mapped categories (`Normal`, `Stressed`, `Depressed`). Developed as part of coursework in **Data Warehousing & Data Mining (DWDM)**.

🔗 **Live Production Application:** [https://mental-health-ai-app-ldakmvakivnws7llfcaajf.streamlit.app/](https://mental-health-ai-app-ldakmvakivnws7llfcaajf.streamlit.app/)  
👨‍💻 **Author:** Shubh Sharma

---

## 📌 Table of Contents
1. [Overview & Project Objectives](#-overview--project-objectives)
2. [Live Application & Architecture](#-live-application--architecture)
3. [Key Features](#-key-features)
4. [Technology Stack](#-technology-stack)
5. [Dataset & Label Mapping Methodology](#-dataset--label-mapping-methodology)
6. [NLP & ML Modeling Pipeline](#-nlp--ml-modeling-pipeline)
7. [Empirical Evaluation & Benchmark](#-empirical-evaluation--benchmark)
8. [Project Structure](#-project-structure)
9. [Local Installation & Setup](#-local-installation--setup)
10. [Reproducing Training & Evaluation](#-reproducing-training--evaluation)
11. [Deployment Workflow](#-deployment-workflow)
12. [Ethical Considerations & Limitations](#-ethical-considerations--limitations)
13. [Author & Contact](#-author--contact)

---

## 🎯 Overview & Project Objectives

Digital mental health text classification explores how linguistic markers in personal reflections, social posts, and journals correlate with emotional distress. The primary objectives of this project are:
1. **End-to-End Pipeline Engineering:** Build a robust, reproducible pipeline covering data ingestion, tokenization, lemmatization, TF-IDF vectorization, model training, serialization, and web delivery.
2. **Algorithm Comparison:** Empirically evaluate multiple classification paradigms (**Multinomial Naive Bayes**, **Logistic Regression**, and **Linear Support Vector Machines**) using strict stratified validation.
3. **Interactive & Responsible Delivery:** Implement an accessible Streamlit interface supporting single-text and multi-message social media timeline analysis, complete with ethical guardrails and real-world crisis resources.

---

## 🏗️ Architecture & Workflow

```mermaid
flowchart LR
    A["Raw Text Input\n(User / Social Posts)"] --> B["NLP Preprocessing\n(Lower, Punctuation,\nLemmatization, Stopwords)"]
    B --> C["TF-IDF Vectorizer\n(15,000 Features,\n1-2 n-grams)"]
    C --> D["Multinomial Naive Bayes\n(Deployed Artifact)"]
    D --> E["Prediction & Probabilities\n(Normal / Stressed / Depressed)"]
    E --> F["Streamlit Dark UI\n(XSS-Safe Highlighting,\nDynamic Bars, Crisis Notice)"]
```

---

## ✨ Key Features

- **Dual Analysis Modes:**
  - **Single Message Mode:** Analyzes a single emotional reflection or status update.
  - **Social Media Timeline Mode:** Analyzes multiple posts (one per line), computing individual votes and an aggregated consensus distribution.
- **XSS-Safe Emotive Keyword Highlighting:** Identifies and visually styles key emotional words (*sad*, *overwhelmed*, *tired*, *anxious*) using sanitized HTML to demonstrate lexical feature impact.
- **Empirical Model Performance Visualizer:** Interactive chart and benchmark table comparing test accuracies and Macro-F1 scores across Naive Bayes, Logistic Regression, and Linear SVC.
- **Dynamic Probability Breakdown:** Matplotlib-rendered bar chart depicting class probabilities.
- **Session History Management:** Tracks up to 10 recent submissions in memory with a one-click session reset button.
- **Responsible Mental Health Notice & Crisis Support:** Prominently links verified 24/7 emergency resources (including Tele-MANAS in India, 988 in the US/Canada, and NHS 111 in the UK).

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Environment** | Python 3.10+ |
| **NLP Preprocessing** | NLTK (Tokenization, WordNet Lemmatization, Stopwords Removal) |
| **Machine Learning** | Scikit-learn (TF-IDF Vectorizer, MultinomialNB, LogisticRegression, LinearSVC, Metric Reporting) |
| **Data Processing** | Pandas, NumPy, Hugging Face Datasets |
| **Visualizations** | Matplotlib, Streamlit Charting |
| **Web Interface & Deployment** | Streamlit, Streamlit Cloud |
| **Testing** | Python `unittest` suite (8 automated unit tests) |

---

## 📊 Dataset & Label Mapping Methodology

The dataset is derived from the verified open-source [`SetFit/emotion`](https://huggingface.co/datasets/SetFit/emotion) corpus (~16,000 records). For this project, raw sub-emotions were mapped into three operational project categories:

| Original Emotion Labels | Project Category | Distribution | Conceptual Mapping |
| :--- | :---: | :---: | :--- |
| `joy`, `love` (Labels 1, 2) | **Normal** | 6,666 (41.7%) | Positive emotional tone, contentment, connection |
| `anger`, `fear` (Labels 3, 4) | **Stressed** | 4,096 (25.6%) | Elevated tension, situational anxiety, irritation |
| `sadness`, `surprise` (Labels 0, 5) | **Depressed** | 5,238 (32.7%) | Low mood, grief, shock, depressive vocabulary |

> ⚠️ **Dataset Limitation Note:** This mapping was established for academic data mining demonstration. Text classification mapped from emotional benchmarks does **not** reflect psychiatric clinical ground truth.

---

## 🧪 Empirical Evaluation & Benchmark

All models were evaluated on a **stratified 20% held-out test split (3,200 samples)** using identical preprocessing and a 15,000-feature unigram + bigram TF-IDF matrix (`random_state=42`):

| Model Architecture | Accuracy | Macro-F1 | Precision (Macro) | Recall (Macro) | Deployment Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Multinomial Naive Bayes** | **89.59%** | **88.87%** | **90.34%** | **88.04%** | **Active Deployed Classifier** (Low latency, minimal memory) |
| **Logistic Regression** | **93.53%** | **93.02%** | **93.31%** | **92.79%** | High-performance linear baseline |
| **Linear Support Vector Machine** | **94.03%** | **93.57%** | **93.63%** | **93.53%** | Highest separation margin benchmark |

### Detailed Performance: Multinomial Naive Bayes (Deployed)
```
              precision    recall  f1-score   support

   Depressed     0.9070    0.8750    0.8907      1048
      Normal     0.8724    0.9797    0.9230      1333
    Stressed     0.9306    0.7863    0.8524       819

    accuracy                         0.8959      3200
   macro avg     0.9034    0.8804    0.8887      3200
weighted avg     0.8986    0.8959    0.8944      3200
```

---

## 📁 Project Structure

```
mental-health-project/
├── app.py                   # Main Streamlit web application & UI logic
├── model.py                 # Data preprocessing, training, benchmark & artifact exporter
├── setup_dataset.py         # Ingestion script downloading and formatting SetFit/emotion
├── test_suite.py            # Automated unittest test suite (8 tests)
├── dataset.csv              # Processed dataset (16,000 rows: text, label)
├── model.pkl                # Serialized trained Multinomial Naive Bayes classifier
├── vectorizer.pkl           # Fitted TF-IDF vectorizer artifact
├── confusion_matrix.png     # High-resolution confusion matrix plot
├── requirements.txt         # Production dependencies for Streamlit Cloud
└── .gitignore               # Environment and cache ignore patterns
```

---

## 💻 Local Installation & Setup

### 1. Clone or Open the Repository
```bash
git clone https://github.com/shubh201203/mental-health-ai-app.git
cd mental-health-ai-app
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
python -m streamlit run app.py
```
The application will launch automatically at `http://localhost:8501`.

---

## 🔬 Reproducing Training & Evaluation

To run the complete data-to-model pipeline:
```bash
# 1. Download & prepare dataset
python setup_dataset.py

# 2. Train models, produce benchmarks, and export artifacts
python model.py

# 3. Run automated tests
python test_suite.py
```

---

## ⚠️ Ethical Considerations & Limitations

1. **Non-Diagnostic:** This tool does **not** provide clinical diagnosis, psychiatric screening, or medical advice.
2. **Lexical Proxy:** Classification is based on surface-level textual sentiment and vocabulary mapped from emotional corpora, not clinical assessments.
3. **False Negatives:** Absence of detected negative sentiment does not imply psychological wellness.
4. **Crisis Disclaimer:** In cases of severe distress or thoughts of self-harm, users should contact certified crisis hotlines immediately (e.g., Tele-MANAS toll-free 14416 in India, or 988 in the US/Canada).

---

## 👨‍💻 Author & Contact

**Shubh Sharma**  
- **GitHub:** [@shubh201203](https://github.com/shubh201203)  
- **LinkedIn:** [Shubh Sharma](https://www.linkedin.com/in/shubhsharmaa/)  
- **Course:** Data Warehousing & Data Mining (DWDM)
