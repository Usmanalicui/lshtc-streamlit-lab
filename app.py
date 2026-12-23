from __future__ import annotations

import csv
from pathlib import Path

import nltk
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from src.lshtc_pipeline import (
    load_lshtc_sample,
    natural_language_model,
    normalize_for_vectorizer,
    parse_feature_input,
    preprocess_text,
)


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "lshtc"
DEMO_FILE = ROOT / "data" / "demo_corpus.csv"


@st.cache_resource
def nltk_resources() -> dict[str, bool]:
    resources = {
        "tokenizer": ("tokenizers/punkt_tab/english", "punkt_tab"),
        "tagger": ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        "ner": ("chunkers/maxent_ne_chunker_tab", "maxent_ne_chunker_tab"),
        "words": ("corpora/words", "words"),
    }
    ready = {}
    for key, (resource, package) in resources.items():
        try:
            nltk.data.find(resource)
            ready[key] = True
        except LookupError:
            ready[key] = bool(nltk.download(package, quiet=True))
    return ready


@st.cache_data
def load_demo_data() -> pd.DataFrame:
    return pd.read_csv(DEMO_FILE)


@st.cache_resource
def fit_demo_model():
    data = load_demo_data()
    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data["category"]
    )
    vectorizer, model = natural_language_model(train["text"].tolist(), train["category"].tolist())
    predictions = model.predict(vectorizer.transform(test["text"].tolist()))
    metrics = {
        "accuracy": accuracy_score(test["category"], predictions),
        "macro_f1": f1_score(test["category"], predictions, average="macro", zero_division=0),
        "report": classification_report(test["category"], predictions, output_dict=True, zero_division=0),
        "test_size": len(test),
    }
    return vectorizer, model, metrics


@st.cache_resource
def fit_lshtc_model():
    data = load_lshtc_sample(DATA_DIR, max_rows=12000)
    X_train, X_test, y_train, y_test = train_test_split(
        data["X"], data["y"], test_size=0.2, random_state=42
    )
    model = __import__("sklearn.multiclass", fromlist=["OneVsRestClassifier"]).OneVsRestClassifier(
        LinearSVC(random_state=42, class_weight="balanced")
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "micro_f1": f1_score(y_test, predicted, average="micro", zero_division=0),
        "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
        "rows": data["rows"],
        "features": data["features"],
    }
    return data, model, metrics


st.set_page_config(page_title="LSHTC NLP Lab", page_icon="🧠", layout="wide")
st.title("LSHTC NLP Lab")
st.caption("A complete, interactive NLP pipeline built for the COMSATS NLP lab brief.")

with st.sidebar:
    st.header("Lab checklist")
    st.markdown("""
    1. Text preprocessing\n
    2. Bag of Words and TF-IDF\n
    3. POS tagging and named entities\n
    4. Multiclass prediction\n
    5. Evaluation metrics\n
    6. Streamlit deployment
    """)
    st.info("The text classifier uses a small labeled demo corpus. The LSHTC4 section below trains on a bounded sample exported from the included database.")

st.subheader("1. Analyze and classify natural-language text")
sample_texts = {
    "Technology": "The software team tested a secure cloud platform and released a faster mobile processor.",
    "Business": "The company forecast revenue growth after the retail market expanded this quarter.",
    "Health": "Doctors studied patient recovery and recommended treatment for heart disease.",
    "Sports": "The coach changed the team lineup before the championship football match.",
    "Education": "Students used online courses and research libraries to prepare for the university exam.",
}
sample_choice = st.selectbox("Try a sample", ["Write my own", *sample_texts.keys()])
initial_text = "" if sample_choice == "Write my own" else sample_texts[sample_choice]
text = st.text_area("Enter a document", value=initial_text, height=120, placeholder="Type a few sentences here…")

if text.strip():
    tokens = preprocess_text(text)
    st.markdown("#### Preprocessing")
    st.write("Stemmed tokens:", tokens if tokens else "No tokens remain after cleaning.")

    st.markdown("#### Bag of Words and TF-IDF")
    corpus = load_demo_data()["text"].tolist()
    bow = CountVectorizer(preprocessor=normalize_for_vectorizer, token_pattern=r"(?u)\b\w+\b", min_df=1)
    tfidf = TfidfVectorizer(preprocessor=normalize_for_vectorizer, token_pattern=r"(?u)\b\w+\b", min_df=1)
    bow.fit(corpus)
    tfidf.fit(corpus)
    bow_row = bow.transform([text]).toarray().ravel()
    tfidf_row = tfidf.transform([text]).toarray().ravel()
    bow_table = pd.DataFrame({"term": bow.get_feature_names_out(), "count": bow_row, "tfidf": tfidf_row})
    bow_table = bow_table[bow_table["count"] > 0].sort_values("tfidf", ascending=False)
    st.dataframe(bow_table.head(20), hide_index=True, use_container_width=True)

    st.markdown("#### POS tagging and named entity recognition")
    resources = nltk_resources()
    try:
        from nltk import ne_chunk, pos_tag, word_tokenize
        nltk_tokens = word_tokenize(text)
        tagged = pos_tag(nltk_tokens)
        entities = []
        for node in ne_chunk(tagged):
            if hasattr(node, "label"):
                entities.append({"entity": " ".join(word for word, _ in node.leaves()), "type": node.label()})
        left, right = st.columns(2)
        left.dataframe(pd.DataFrame(tagged, columns=["token", "POS"]), hide_index=True, use_container_width=True)
        right.dataframe(pd.DataFrame(entities, columns=["entity", "type"]), hide_index=True, use_container_width=True)
        if not entities:
            right.caption("No named entities were identified in this input.")
    except LookupError as exc:
        st.warning(f"NLTK resources are not available yet: {exc}")

    st.markdown("#### Multiclass prediction")
    vectorizer, classifier, metrics = fit_demo_model()
    predicted = classifier.predict(vectorizer.transform([text]))[0]
    st.success(f"Predicted category: **{predicted}**")

    st.markdown("#### Model evaluation")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col_b.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    col_c.metric("Held-out examples", metrics["test_size"])
    report = pd.DataFrame(metrics["report"]).T
    st.dataframe(report.round(3), use_container_width=True)

st.divider()
st.subheader("2. LSHTC4 sparse-vector classifier")
st.write("The LSHTC4 data encodes labels and feature IDs as sparse vectors. Enter feature IDs such as `8:1 18:2`; raw prose needs a term dictionary, which is not included with this dataset.")
lshtc_input = st.text_input("LSHTC feature vector", placeholder="8:1 18:2")
train_file_present = any((DATA_DIR / name).is_file() for name in ("train_sample.txt", "train.txt", "train", "train.zip", "train-remapped.zip"))
if train_file_present:
    try:
        lshtc_data, lshtc_classifier, lshtc_metrics = fit_lshtc_model()
        a, b, c = st.columns(3)
        a.metric("Sample rows", lshtc_metrics["rows"])
        b.metric("Features", lshtc_metrics["features"])
        c.metric("Micro F1", f"{lshtc_metrics['micro_f1']:.3f}")
        st.caption(f"Macro F1 on held-out rows: {lshtc_metrics['macro_f1']:.3f}. Results use a bounded, reproducible sample of the full LSHTC4 database.")
        if lshtc_input.strip():
            vector = parse_feature_input(lshtc_input, lshtc_data["feature_columns"])
            predicted = lshtc_classifier.predict(vector)[0]
            categories = [label for label, flag in zip(lshtc_data["labels"], predicted) if flag]
            st.success("Predicted LSHTC label IDs: " + (", ".join(map(str, categories)) if categories else "No labels predicted"))
    except Exception as exc:
        st.error(f"Could not load the LSHTC data: {exc}")
else:
    st.info("The LSHTC4 database files are included. Add the exported `data/lshtc/train_sample.txt` file to enable this section. The natural-language lab demo above remains available.")

