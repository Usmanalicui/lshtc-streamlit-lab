from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
except ImportError:  # pragma: no cover - requirements install NLTK
    stopwords = None
    PorterStemmer = None


FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "i", "in",
    "is", "it", "its", "of", "on", "or", "our", "she", "that", "the",
    "their", "them", "they", "this", "to", "was", "we", "were", "will",
    "with", "you", "your",
}
_STEMMER = PorterStemmer() if PorterStemmer else None


def get_stopwords() -> set[str]:
    if stopwords is not None:
        try:
            return set(stopwords.words("english"))
        except LookupError:
            pass
    return FALLBACK_STOPWORDS


def preprocess_text(text: str) -> list[str]:
    """Lowercase, clean punctuation with a regular expression, tokenize, filter, stem."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = re.findall(r"\b[a-z0-9]+\b", cleaned)
    stops = get_stopwords()
    tokens = [token for token in tokens if token not in stops]
    if _STEMMER:
        tokens = [_STEMMER.stem(token) for token in tokens]
    return tokens


def normalize_for_vectorizer(text: str) -> str:
    return " ".join(preprocess_text(text))


def parse_lshtc_line(line: str) -> tuple[list[int], list[tuple[int, float]]]:
    """Parse a Kaggle LSHTC line: label IDs followed by feature:value pairs."""
    line = line.strip()
    if not line:
        return [], []
    feature_start = re.search(r"\s*\d+:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", line)
    if feature_start:
        head = line[: feature_start.start()]
        feature_text = line[feature_start.start() :]
    else:
        head, feature_text = line, ""
    labels = [int(value) for value in re.findall(r"\d+", head)]
    features = [(int(index), float(value)) for index, value in re.findall(
        r"(\d+):([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", feature_text
    )]
    return labels, features


def _candidate_training_files(root: Path) -> Iterable[Path | tuple[Path, str]]:
    for candidate in (
        root / "train_sample.txt",
        root / "train.txt",
        root / "train",
        root / "train-remapped.txt",
        root / "train-remapped",
    ):
        if candidate.is_file():
            yield candidate
    for archive in (root / "train.zip", root / "train-remapped.zip"):
        if archive.is_file():
            with zipfile.ZipFile(archive) as zf:
                member = next((name for name in zf.namelist() if not name.endswith("/")), None)
                if member:
                    yield (archive, member)


def _iter_training_lines(source: Path | tuple[Path, str]):
    if isinstance(source, tuple):
        archive, member = source
        with zipfile.ZipFile(archive) as zf, zf.open(member, "r") as stream:
            yield from stream
    else:
        with source.open("rb") as stream:
            yield from stream


def load_lshtc_sample(data_dir: str | Path, max_rows: int = 12000) -> dict:
    """Read a bounded prefix of the LSHTC training file into a sparse matrix."""
    root = Path(data_dir)
    train_path = next(iter(_candidate_training_files(root)), None)
    if train_path is None:
        raise FileNotFoundError(
            f"No LSHTC training file found in {root}. Expected train.txt or train.zip."
        )

    parsed_rows: list[tuple[list[int], list[tuple[int, float]]]] = []
    for raw in _iter_training_lines(train_path):
        if len(parsed_rows) >= max_rows:
            break
        try:
            line = raw.decode("utf-8", errors="ignore")
        except AttributeError:
            line = str(raw)
        labels, features = parse_lshtc_line(line)
        if features:
            parsed_rows.append((labels, features))

    if len(parsed_rows) < 10:
        raise ValueError("The LSHTC training file contains too few readable rows for a demo.")

    label_counts = Counter(label for labels, _ in parsed_rows for label in labels)
    selected_labels = [label for label, _ in label_counts.most_common(15)]
    selected_set = set(selected_labels)
    kept_rows = [(labels, features) for labels, features in parsed_rows if selected_set.intersection(labels)]
    if len(kept_rows) < 10:
        raise ValueError("Could not find enough labelled rows in the sampled LSHTC data.")

    feature_ids = sorted({feature_id for _, features in kept_rows for feature_id, _ in features})
    feature_columns = {feature_id: index for index, feature_id in enumerate(feature_ids)}
    row_indices: list[int] = []
    col_indices: list[int] = []
    values: list[float] = []
    label_rows: list[list[int]] = []
    for row_index, (labels, features) in enumerate(kept_rows):
        label_rows.append([label for label in labels if label in selected_set])
        for feature_id, value in features:
            row_indices.append(row_index)
            col_indices.append(feature_columns[feature_id])
            values.append(value)
    matrix = csr_matrix((values, (row_indices, col_indices)), shape=(len(kept_rows), len(feature_ids)), dtype=np.float32)
    mlb = MultiLabelBinarizer(classes=selected_labels)
    targets = mlb.fit_transform(label_rows)
    return {
        "X": matrix,
        "y": targets,
        "labels": selected_labels,
        "feature_columns": feature_columns,
        "rows": len(kept_rows),
        "features": len(feature_ids),
        "source": str(train_path),
    }


def parse_feature_input(text: str, feature_columns: dict[int, int]) -> csr_matrix:
    """Accept feature:value pairs or feature IDs as space-separated tokens."""
    pairs = re.findall(r"(\d+)\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", text)
    if not pairs:
        ids = re.findall(r"\d+", text)
        pairs = [(value, "1") for value in ids]
    row, col, values = [], [], []
    for feature_id, value in pairs:
        feature = int(feature_id)
        if feature in feature_columns:
            row.append(0)
            col.append(feature_columns[feature])
            values.append(float(value))
    return csr_matrix((values, (row, col)), shape=(1, len(feature_columns)), dtype=np.float32)


def evaluate_multilabel(model, X_test, y_test, labels: list[int]) -> dict:
    predicted = model.predict(X_test)
    return {
        "micro_f1": float(f1_score(y_test, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        "report": classification_report(y_test, predicted, target_names=[str(x) for x in labels], zero_division=0, output_dict=True),
    }


def natural_language_model(texts: list[str], labels: list[str]):
    vectorizer = TfidfVectorizer(preprocessor=normalize_for_vectorizer, token_pattern=r"(?u)\b\w+\b", min_df=1)
    X = vectorizer.fit_transform(texts)
    model = LinearSVC(random_state=42, class_weight="balanced")
    model.fit(X, labels)
    return vectorizer, model

