import re
from pathlib import Path

import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

CLEANED_PATH = "dataset/clean_ecommerceDataset.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 42


df = pd.read_csv(CLEANED_PATH)

expected_columns = {"category", "text"}
if not expected_columns.issubset(df.columns):
    raise ValueError(f"Expected columns {expected_columns}, but got {list(df.columns)}")

# drop empty rows
df["category"] = df["category"].fillna("").astype(str).str.strip()
df["text"] = df["text"].fillna("").astype(str).str.strip()
df = df[(df["category"] != "") & (df["text"] != "")].copy()

print("\n=== 1) LOAD CLEANED DATA ===")
print("Rows:   ", len(df))
print("Columns:", list(df.columns))
print("Category counts:")
print(df["category"].value_counts().to_string())

X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\n=== 2) TRAIN/TEST SPLIT (IN MEMORY ONLY) ===")
print("Train rows:", len(X_train))
print("Test rows: ", len(X_test))
print("Total:     ", len(X_train) + len(X_test))

print("\nTrain category distribution (%):")
print((y_train.value_counts(normalize=True) * 100).round(2).to_string())
print("\nTest category distribution (%):")
print((y_test.value_counts(normalize=True) * 100).round(2).to_string())


def basic_clean(text: str) -> str:
    """Lowercase, remove symbols and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


try:
    nltk_stopwords = set(stopwords.words("english"))
except LookupError:
    print("\nNLTK stopwords not found. Downloading now...")
    nltk.download("stopwords")
    nltk_stopwords = set(stopwords.words("english"))

print("\n=== 3) STOPWORDS (NLTK) ===")
print("Stopword count:", len(nltk_stopwords))
print("Includes 'not'?:", "not" in nltk_stopwords)
print("Includes 'no'? :", "no" in nltk_stopwords)


def remove_stopwords(text: str) -> str:
    """Remove NLTK English stopwords after basic cleaning."""
    tokens = text.split()
    kept = [token for token in tokens if token not in nltk_stopwords]
    return " ".join(kept)


X_train_keep = X_train.apply(basic_clean)
X_test_keep = X_test.apply(basic_clean)

X_train_nostop = X_train_keep.apply(remove_stopwords)
X_test_nostop = X_test_keep.apply(remove_stopwords)

print("\n=== 4) PREPROCESSING CHECK ===")
print("Example original:         ", str(X_train.iloc[0])[:120])
print("Example cleaned (keep):   ", X_train_keep.iloc[0][:120])
print("Example cleaned (no stop):", X_train_nostop.iloc[0][:120])


def show_tfidf_result(name: str, vectorizer: TfidfVectorizer, Xtr_text, Xte_text) -> None:
    """Fit TF-IDF on train, transform train/test, and print useful info."""
    Xtr_tfidf = vectorizer.fit_transform(Xtr_text)

    Xte_tfidf = vectorizer.transform(Xte_text)

    feature_names = vectorizer.get_feature_names_out()

    print(f"\n--- {name} ---")
    print("Train TF-IDF shape:", Xtr_tfidf.shape, "(rows, features)")
    print("Test  TF-IDF shape:", Xte_tfidf.shape, "(rows, features)")
    print("Number of features:", len(feature_names))
    print("Sample features:   ", list(feature_names[:15]))
    print("Same feature columns for train and test:", Xtr_tfidf.shape[1] == Xte_tfidf.shape[1])


print("\n=== 5) TF-IDF EXPERIMENTS ===")

vec_keep_uni = TfidfVectorizer(
    lowercase=False,
    stop_words=None,
    ngram_range=(1, 1),
)
show_tfidf_result("Keep stopwords | Unigrams (1,1)", vec_keep_uni, X_train_keep, X_test_keep)

vec_keep_bi = TfidfVectorizer(
    lowercase=False,
    stop_words=None,
    ngram_range=(1, 2),
)
show_tfidf_result("Keep stopwords | Unigrams+Bigrams (1,2)", vec_keep_bi, X_train_keep, X_test_keep)

vec_nostop_uni = TfidfVectorizer(
    lowercase=False,
    stop_words=None,
    ngram_range=(1, 1),
)
show_tfidf_result("Remove stopwords | Unigrams (1,1)", vec_nostop_uni, X_train_nostop, X_test_nostop)

vec_nostop_bi = TfidfVectorizer(
    lowercase=False,
    stop_words=None,
    ngram_range=(1, 2),
)
show_tfidf_result("Remove stopwords | Unigrams+Bigrams (1,2)", vec_nostop_bi, X_train_nostop, X_test_nostop)
