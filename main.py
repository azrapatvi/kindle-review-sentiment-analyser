import joblib
import pandas as pd
import streamlit as st

from utils import clean_text, lemmatization

MODEL_PATH = "models/model_bundle.joblib"

st.set_page_config(page_title="Kindle Sentiment Analyser", page_icon="📚")
st.title("📚 Kindle Review Sentiment Analyser")
st.write("Enter a Kindle review below and click **Predict** to see the sentiment.")


model, tfidf = joblib.load(MODEL_PATH)

review = st.text_area("Review Text", placeholder="e.g. This book was absolutely fantastic...", height=150)

if st.button("Predict"):
    if not review.strip():
        st.warning("Please enter some review text first.")
    else:
        with st.spinner("Analysing..."):
            new_df = pd.DataFrame({"text": [review]})
            new_df["cleaned_text"] = new_df["text"].apply(clean_text)
            corpus = lemmatization(new_df)
            X = tfidf.transform(corpus)
            label = model.predict(X)[0]

        if label == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")