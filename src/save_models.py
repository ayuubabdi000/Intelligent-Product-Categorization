import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

CLEANED_PATH = Path("dataset/clean_ecommerceDataset.csv")
MODELS_DIR = Path("models")

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "product_category_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.joblib"

TEST_SIZE = 0.2
RANDOM_STATE = 42  # same split as train.py

# best setup from train.py
BEST_MODEL_NAME = "Linear SVM"
BEST_PREPROCESSING = "keep_stopwords"
BEST_NGRAM_RANGE = (1, 1)

print("\n=== 0) SETTINGS ===")
print("Cleaned data file:", CLEANED_PATH)
print("Models dir:       ", MODELS_DIR)
print("Best model:       ", BEST_MODEL_NAME)
print("Preprocessing:    ", BEST_PREPROCESSING)
print("N-grams:          ", BEST_NGRAM_RANGE)
print("Note: No train.csv / test.csv will be saved.")

if not CLEANED_PATH.exists():
    raise FileNotFoundError(
        "Could not find the cleaned CSV file. Please update CLEANED_PATH."
    )

MODELS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CLEANED_PATH)

# drop empty rows
df["category"] = df["category"].fillna("").astype(str).str.strip()
df["text"] = df["text"].fillna("").astype(str).str.strip()
df = df[(df["category"] != "") & (df["text"] != "")].copy()

print("\n=== 1) LOAD CLEANED DATA ===")
print("Rows:   ", len(df))
print("Columns:", list(df.columns))

X = df["text"]
y = df["category"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\n=== 2) TRAIN/TEST SPLIT (IN MEMORY ONLY) ===")
print("Train rows:", len(X_train_text))
print("Test rows: ", len(X_test_text))


def basic_clean(text: str) -> str:
    """Lowercase, remove symbols and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


X_train_clean = X_train_text.apply(basic_clean)
X_test_clean = X_test_text.apply(basic_clean)

print("\n=== 3) PREPROCESSING ===")
print("Applied basic_clean (keep stopwords).")

# fit on train only
vectorizer = TfidfVectorizer(
    lowercase=False,
    stop_words=None,
    ngram_range=BEST_NGRAM_RANGE,
)

X_train_tfidf = vectorizer.fit_transform(X_train_clean)
X_test_tfidf = vectorizer.transform(X_test_clean)

model = LinearSVC(random_state=RANDOM_STATE)
model.fit(X_train_tfidf, y_train)

# should match the train.py scores
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n=== 4) MODEL TRAINED (BEST SETTING) ===")
print("Train TF-IDF shape:", X_train_tfidf.shape)
print("Test  TF-IDF shape:", X_test_tfidf.shape)
print("Accuracy:", round(acc, 4))
print("Macro F1:", round(macro_f1, 4))

metadata = {
    "model_name": BEST_MODEL_NAME,
    "preprocessing": BEST_PREPROCESSING,
    "ngram_range": BEST_NGRAM_RANGE,
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "labels": sorted(y_train.unique().tolist()),
    "cleaned_data_path": str(CLEANED_PATH),
}

joblib.dump(vectorizer, VECTORIZER_PATH)
joblib.dump(model, MODEL_PATH)
joblib.dump(metadata, METADATA_PATH)

print("\n=== 5) SAVED ARTIFACTS ===")
print("Saved vectorizer:", VECTORIZER_PATH.resolve())
print("Saved model:     ", MODEL_PATH.resolve())
print("Saved metadata:  ", METADATA_PATH.resolve())

# reload and check it still works
loaded_vectorizer = joblib.load(VECTORIZER_PATH)
loaded_model = joblib.load(MODEL_PATH)
loaded_metadata = joblib.load(METADATA_PATH)

print("\n=== 6) LOAD-BACK CHECK ===")
print("Loaded metadata:", loaded_metadata)

sample_texts = [
    "Samsung Galaxy S24 Ultra 256GB Smartphone",
    "Men's cotton casual slim fit shirt, full sleeves, blue, size large",
    "Non-stick aluminum cooking pan with glass lid for kitchen use",
]

sample_cleaned = [basic_clean(t) for t in sample_texts]
sample_tfidf = loaded_vectorizer.transform(sample_cleaned)
sample_preds = loaded_model.predict(sample_tfidf)

print("\nSample predictions using LOADED model + vectorizer:")
for text, pred in zip(sample_texts, sample_preds):
    print("- Input:    ", text)
    print("  Predicted:", pred)
