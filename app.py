"""News Topic Classifier: Streamlit web app (AIC354 Assignment 4, Abdul Muqeet).

Loads the TF-IDF pipeline trained in News_Topic_Classification.ipynb. If the saved model cannot be loaded
(e.g. scikit-learn version mismatch) and data/ag_news_train.csv exists, it retrains a Linear SVM.
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_PATH = "model/news_model.joblib"
DATA_PATH = "data/ag_news_train.csv"
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
AGENCIES = {"reuters", "afp", "ap"}

st.set_page_config(page_title="News Topic Classifier", page_icon="🗞️", layout="centered")


def clean_text(s: str) -> str:
    s = str(s).lower().replace("\\", " ")
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"\([^)]{0,30}\)", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return " ".join(w for w in s.split() if w not in AGENCIES)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    try:
        b = joblib.load(MODEL_PATH)
        return b["pipeline"], b
    except Exception:
        if not os.path.exists(DATA_PATH):
            raise
        df = pd.read_csv(DATA_PATH, header=None, names=["label", "title", "description"])
        X = (df["title"].fillna("") + " " + df["description"].fillna("")).apply(clean_text).tolist()
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3,
                                      stop_words="english", sublinear_tf=True)),
            ("clf", LinearSVC(C=0.5, random_state=42)),
        ]).fit(X, df["label"].to_numpy() - 1)
        return pipe, {"model_name": "Linear SVM (retrained)"}


def class_scores(pipe, text):
    x = clean_text(text)
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba([x])[0]
    d = pipe.decision_function([x])[0]
    e = np.exp(d - d.max())
    return e / e.sum()


def top_words(pipe, text, cls, k=6):
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        w = clf.coef_[cls]
    elif hasattr(clf, "feature_log_prob_"):
        w = clf.feature_log_prob_[cls] - clf.feature_log_prob_.mean(axis=0)
    else:
        return []
    tf = pipe.named_steps["tfidf"]
    v = tf.transform([clean_text(text)])
    f = tf.get_feature_names_out()
    c = sorted(((f[i], v[0, i] * w[i]) for i in v.nonzero()[1]), key=lambda kv: -kv[1])
    return [t for t, s in c[:k] if s > 0]


EXAMPLES = {
    "Business": ("Central bank raises interest rates as inflation stays high", ""),
    "Sports": ("Barcelona beat Real Madrid 3-1 in a thrilling derby", ""),
    "Sci/Tech": ("Google launches new search tool powered by artificial intelligence", ""),
    "World": ("UN Security Council meets over ceasefire in the region", ""),
}

pipe, info = load_model()

st.title("🗞️ News Topic Classifier")
st.caption("Enter a news headline (and optionally a short description). The model predicts: World, Sports, Business or Sci/Tech.")

choice = st.selectbox("Try an example (optional)", ["(write my own)"] + list(EXAMPLES))
d_title, d_desc = EXAMPLES.get(choice, ("", ""))
title = st.text_input("Headline", value=d_title, key=f"t_{choice}")
desc = st.text_area("Description (optional, improves accuracy)", value=d_desc, height=100, key=f"d_{choice}")

if st.button("Classify", type="primary"):
    if len(title.split()) < 3:
        st.warning("Please enter a headline with at least 3 words.")
    else:
        text = f"{title} {desc}"
        s = class_scores(pipe, text)
        k = int(np.argmax(s))
        st.success(f"Predicted topic: **{CLASSES[k]}**  (confidence {s[k]:.0%})")
        st.bar_chart(pd.DataFrame({"score": s}, index=CLASSES))
        words = top_words(pipe, text, k)
        if words:
            st.markdown(f"**Words supporting {CLASSES[k]}:** " + ", ".join(words))

with st.expander("About this model"):
    if "test_accuracy" in info:
        st.markdown(
            f"* Model: **{info['model_name']}** on TF-IDF features (words and word pairs).\n"
            f"* AG News test set (7,600 articles): accuracy **{info['test_accuracy']:.1%}**, macro F1 **{info['test_macro_f1']:.1%}**.\n"
            f"* 20 real BBC headlines: accuracy **{info['bbc_accuracy']:.0%}** (tiny sample).\n"
            "* Final model trained on all 127,600 AG News articles (2004-2005 news).\n"
            "* **Limitations:** only 4 coarse topics, older training data, and headline-only input is less accurate."
        )
    else:
        st.markdown(f"* Model: **{info['model_name']}** (retrained from `data/`).")
