# kindle-review-sentiment-analyser

A machine learning project that classifies Kindle book reviews as **Positive** or **Negative** using NLP and a Naive Bayes model — with a clean Streamlit web UI.

---

## Demo

Enter any book review → click **Predict** → get instant sentiment result.

---

## Project Structure

```
kindle-review-sentiment-analyser/
│
├── data/
│   └── kindle_reviews.csv         # Raw dataset
│
├── models/
│   └── model_bundle.joblib        # Saved model + TF-IDF vectorizer
│
├── notebooks/
│   └── kindle_review_sentiment_analysis.ipynb  # Training & EDA notebook
│
├── main.py                        # Streamlit app (run this)
├── utils.py                       # Text cleaning & lemmatization
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Language**: Python 3.x
- **UI**: Streamlit
- **ML Model**: Multinomial Naive Bayes (scikit-learn)
- **NLP**: NLTK (tokenization, POS tagging, lemmatization, stopwords)
- **Vectorizer**: TF-IDF (unigrams + bigrams, top 5000 features)
- **Class Imbalance**: SMOTE (imbalanced-learn)
- **Model Persistence**: Joblib

---

## How It Works

1. Raw review text is cleaned — URLs, HTML tags, special characters, and stopwords removed
2. Tokens are POS-tagged and lemmatized using WordNet
3. TF-IDF vectorizer transforms text into numerical features
4. Trained Multinomial Naive Bayes model predicts sentiment

Ratings < 3 → **Negative (0)** | Ratings ≥ 3 → **Positive (1)**

---

## Setup & Run

### 1. Clone the repo

```bash
git clone https://github.com/your-username/kindle-review-sentiment-analyser.git
cd kindle-review-sentiment-analyser
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run main.py
```

The app will open automatically in your browser at `http://localhost:8501`

> **Note:** The model is already trained and saved in `models/model_bundle.joblib`.  
> To retrain, run the notebook `notebooks/kindle_review_sentiment_analysis.ipynb`.

---

## Requirements

```
streamlit
scikit-learn
imbalanced-learn
nltk
pandas
numpy
beautifulsoup4
lxml
joblib
```

---

## Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~90%   |
| Precision | ~90%   |
| Recall    | ~90%   |

> Exact scores will vary based on your dataset split.

---

## Dataset

[Kindle Store Reviews — Amazon](https://www.kaggle.com/datasets/bharadwaj6/kindle-reviews) from Kaggle.

---

## Author

Made with 📚 and Python.
