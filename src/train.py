import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

CLEANED_PATH = Path("dataset/clean_ecommerceDataset.csv")
REPORTS_DIR = Path("reports")

TEST_SIZE = 0.2
RANDOM_STATE = 42

print("\n=== 0) SETTINGS ===")
print("Cleaned data file:", CLEANED_PATH)
print("Reports dir:      ", REPORTS_DIR)
print("Test size:        ", TEST_SIZE)
print("Random state:     ", RANDOM_STATE)
print("Note: No train.csv / test.csv will be saved.")

if not CLEANED_PATH.exists():
    raise FileNotFoundError(
        "Could not find the cleaned CSV file. Please update CLEANED_PATH."
    )

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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


try:
    nltk_stopwords = set(stopwords.words("english"))
except LookupError:
    print("\nNLTK stopwords not found. Downloading now...")
    nltk.download("stopwords")
    nltk_stopwords = set(stopwords.words("english"))


def remove_stopwords(text: str) -> str:
    """Remove NLTK English stopwords after basic cleaning."""
    tokens = text.split()
    return " ".join(token for token in tokens if token not in nltk_stopwords)


X_train_keep = X_train_text.apply(basic_clean)
X_test_keep = X_test_text.apply(basic_clean)

X_train_nostop = X_train_keep.apply(remove_stopwords)
X_test_nostop = X_test_keep.apply(remove_stopwords)

print("\n=== 3) PREPROCESSING READY ===")
print("Stopword list: NLTK English")
print("Stopword count:", len(nltk_stopwords))
print("Includes 'not'?:", "not" in nltk_stopwords)
print("Includes 'no'? :", "no" in nltk_stopwords)


def make_vectorizer(ngram_range):
    """Create a TF-IDF vectorizer with the chosen n-gram setting."""
    return TfidfVectorizer(
        lowercase=False,
        stop_words=None,
        ngram_range=ngram_range,
    )


def make_model(model_name):
    """Create a fresh model instance for each experiment."""
    if model_name == "Multinomial Naive Bayes":
        return MultinomialNB()
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if model_name == "Linear SVM":
        return LinearSVC(random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model: {model_name}")


def evaluate_model(y_true, y_pred):
    """Accuracy, precision, recall and F1."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, labels, title, filename):
    """Save a confusion matrix image to reports/."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=150)
    plt.close()


# try every combination
preprocess_options = {
    "keep_stopwords": (X_train_keep, X_test_keep),
    "remove_stopwords_nltk": (X_train_nostop, X_test_nostop),
}

ngram_options = {
    "unigrams (1,1)": (1, 1),
    "unigrams+bigrams (1,2)": (1, 2),
}

model_names = [
    "Multinomial Naive Bayes",
    "Logistic Regression",
    "Linear SVM",
]

labels = sorted(y_train.unique())
results = []
best = None

print("\n=== 5) TRAINING & EVALUATION ===")
print("Labels:", labels)
print("Total experiments:", len(preprocess_options) * len(ngram_options) * len(model_names))

for prep_name, (Xtr_text, Xte_text) in preprocess_options.items():
    for ngram_name, ngram_range in ngram_options.items():
        vectorizer = make_vectorizer(ngram_range)
        Xtr_tfidf = vectorizer.fit_transform(Xtr_text)
        Xte_tfidf = vectorizer.transform(Xte_text)

        for model_name in model_names:
            model = make_model(model_name)
            model.fit(Xtr_tfidf, y_train)
            y_pred = model.predict(Xte_tfidf)

            metrics = evaluate_model(y_test, y_pred)
            row = {
                "preprocessing": prep_name,
                "ngrams": ngram_name,
                "model": model_name,
                "features": Xtr_tfidf.shape[1],
                **metrics,
            }
            results.append(row)

            print(
                f"\n[{prep_name} | {ngram_name} | {model_name}] "
                f"acc={metrics['accuracy']:.4f} "
                f"macro_f1={metrics['f1_macro']:.4f} "
                f"macro_precision={metrics['precision_macro']:.4f} "
                f"macro_recall={metrics['recall_macro']:.4f}"
            )

            if best is None or metrics["f1_macro"] > best["metrics"]["f1_macro"]:
                best = {
                    "preprocessing": prep_name,
                    "ngrams": ngram_name,
                    "ngram_range": ngram_range,
                    "model_name": model_name,
                    "metrics": metrics,
                    "vectorizer": vectorizer,
                    "model": model,
                    "y_pred": y_pred,
                    "Xtr_tfidf_shape": Xtr_tfidf.shape,
                    "Xte_tfidf_shape": Xte_tfidf.shape,
                }

results_df = pd.DataFrame(results).sort_values(
    by=["f1_macro", "accuracy"], ascending=False
).reset_index(drop=True)

print("\n=== 6) COMPARISON TABLE (sorted by macro F1) ===")
display_cols = [
    "model", "preprocessing", "ngrams", "features",
    "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
]
print(results_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

results_csv_path = REPORTS_DIR / "model_comparison.csv"
results_df.to_csv(results_csv_path, index=False)
print("\nSaved comparison table:", results_csv_path)

print("\n=== 7) BEST MODEL (by macro F1) ===")
print("Model:        ", best["model_name"])
print("Preprocessing:", best["preprocessing"])
print("N-grams:      ", best["ngrams"])
print("Train shape:  ", best["Xtr_tfidf_shape"])
print("Test shape:   ", best["Xte_tfidf_shape"])
print("Accuracy:     ", round(best["metrics"]["accuracy"], 4))
print("Macro Precision:", round(best["metrics"]["precision_macro"], 4))
print("Macro Recall:   ", round(best["metrics"]["recall_macro"], 4))
print("Macro F1:       ", round(best["metrics"]["f1_macro"], 4))
print("Weighted F1:    ", round(best["metrics"]["f1_weighted"], 4))

print("\nClassification report (best model):")
report_text = classification_report(y_test, best["y_pred"], digits=4, zero_division=0)
print(report_text)

report_path = REPORTS_DIR / "best_model_classification_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("BEST MODEL (by macro F1)\n")
    f.write(f"Model: {best['model_name']}\n")
    f.write(f"Preprocessing: {best['preprocessing']}\n")
    f.write(f"N-grams: {best['ngrams']}\n")
    f.write(f"Train shape: {best['Xtr_tfidf_shape']}\n")
    f.write(f"Test shape: {best['Xte_tfidf_shape']}\n")
    f.write(f"Accuracy: {best['metrics']['accuracy']:.6f}\n")
    f.write(f"Macro Precision: {best['metrics']['precision_macro']:.6f}\n")
    f.write(f"Macro Recall: {best['metrics']['recall_macro']:.6f}\n")
    f.write(f"Macro F1: {best['metrics']['f1_macro']:.6f}\n")
    f.write(f"Weighted F1: {best['metrics']['f1_weighted']:.6f}\n\n")
    f.write("Classification report:\n")
    f.write(report_text)
print("Saved classification report:", report_path)

print("Confusion matrix (best model):")
cm = confusion_matrix(y_test, best["y_pred"], labels=labels)
cm_df = pd.DataFrame(cm, index=[f"actual_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
print(cm_df.to_string())

save_confusion_matrix(
    y_test,
    best["y_pred"],
    labels,
    title=f"Confusion Matrix - {best['model_name']} ({best['preprocessing']}, {best['ngrams']})",
    filename="best_model_confusion_matrix.png",
)
print("Saved confusion matrix image:", REPORTS_DIR / "best_model_confusion_matrix.png")

best_info_path = REPORTS_DIR / "best_model_info.txt"
with open(best_info_path, "w", encoding="utf-8") as f:
    f.write(f"model_name={best['model_name']}\n")
    f.write(f"preprocessing={best['preprocessing']}\n")
    f.write(f"ngrams={best['ngrams']}\n")
    f.write(f"macro_f1={best['metrics']['f1_macro']:.6f}\n")
print("Saved best model info:", best_info_path)
