import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

CLEANED_PATH = Path("dataset/clean_ecommerceDataset.csv")
REPORTS_DIR = Path("reports")

TEST_SIZE = 0.2
RANDOM_STATE = 42  # same split as train.py


BEST_MODEL_NAME = "Linear SVM"
BEST_PREPROCESSING = "keep_stopwords"
BEST_NGRAM_RANGE = (1, 1)

print("\n=== 0) SETTINGS ===")
print("Cleaned data file:", CLEANED_PATH)
print("Best model (Phase 5):", BEST_MODEL_NAME)
print("Preprocessing:       ", BEST_PREPROCESSING)
print("N-grams:             ", BEST_NGRAM_RANGE)
print("Note: No train.csv / test.csv will be saved.")

if not CLEANED_PATH.exists():
    raise FileNotFoundError(
        "Could not find the cleaned CSV file. Please update CLEANED_PATH."
    )

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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
print("Example cleaned text:", X_train_clean.iloc[0][:140])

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

y_pred = model.predict(X_test_tfidf)

print("\n=== 4) BEST MODEL RECREATED ===")
print("Train TF-IDF shape:", X_train_tfidf.shape)
print("Test  TF-IDF shape:", X_test_tfidf.shape)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1:", round(f1_score(y_test, y_pred, average="macro"), 4))

# collect wrong predictions
results_df = pd.DataFrame({
    "text": X_test_text.values,
    "cleaned_text": X_test_clean.values,
    "actual_category": y_test.values,
    "predicted_category": y_pred,
})

results_df["is_correct"] = results_df["actual_category"] == results_df["predicted_category"]

errors_df = results_df[~results_df["is_correct"]].copy()
correct_df = results_df[results_df["is_correct"]].copy()

print("\n=== 5) ERROR OVERVIEW ===")
print("Total test rows: ", len(results_df))
print("Correct predictions:", len(correct_df))
print("Incorrect predictions:", len(errors_df))
print("Error rate:", round(len(errors_df) / len(results_df), 4))

# look at 5 random errors

print("\n=== 6) INSPECT 5 INCORRECT PREDICTIONS ===")

sample_errors = errors_df.sample(n=min(5, len(errors_df)), random_state=RANDOM_STATE).copy()


def guess_reason(row) -> str:
    """Rule-based guess at why a row was misclassified."""
    text = row["cleaned_text"]
    actual = row["actual_category"]
    predicted = row["predicted_category"]

    reasons = []

    word_count = len(text.split())
    if word_count < 15:
        reasons.append("the text is short, so there are fewer useful words for the model")

    home_words = ["home", "kitchen", "decor", "wall", "lamp", "light", "bed", "furniture", "storage", "gift"]
    book_words = ["book", "author", "edition", "pages", "paperback", "novel", "reading", "publisher"]
    elec_words = ["battery", "usb", "bluetooth", "wireless", "charger", "phone", "laptop", "camera", "electronic"]
    cloth_words = ["shirt", "tshirt", "jeans", "cotton", "men", "women", "wear", "size", "dress", "shoes"]

    has_home = any(w in text for w in home_words)
    has_book = any(w in text for w in book_words)
    has_elec = any(w in text for w in elec_words)
    has_cloth = any(w in text for w in cloth_words)

    # reason based on the confused pair
    pair = {actual, predicted}
    if pair == {"Books", "Household"}:
        reasons.append("words like print/paper/design/poster can appear in both books/printed items and home decor")
    elif pair == {"Electronics", "Household"}:
        reasons.append("some household items are electronic (lights/appliances), so electronics and household words overlap")
    elif pair == {"Clothing & Accessories", "Household"}:
        reasons.append("material/fabric/gift words can overlap between accessories and household products")
    elif pair == {"Electronics", "Clothing & Accessories"}:
        reasons.append("accessory-style product names can overlap (e.g., watch/strap/case) and confuse categories")
    elif pair == {"Books", "Electronics"}:
        reasons.append("product text may include technical or media-related words that appear in both categories")
    elif pair == {"Books", "Clothing & Accessories"}:
        reasons.append("the title/description may contain mixed or generic words that are not strongly category-specific")

    signal_count = sum([has_home, has_book, has_elec, has_cloth])
    if signal_count >= 2:
        reasons.append("the description contains words that could belong to more than one category")

    if not reasons:
        reasons.append("the product text contains ambiguous words, and TF-IDF may have weighted misleading keywords")

    return "; ".join(reasons) + "."


for i, (_, row) in enumerate(sample_errors.iterrows(), start=1):
    reason = guess_reason(row)
    print(f"\n--- Error {i} ---")
    print("Actual category:   ", row["actual_category"])
    print("Predicted category:", row["predicted_category"])
    print("Text (first 250 chars):")
    print(row["text"][:250])
    print("Likely reason:", reason)

sample_to_save = sample_errors[["actual_category", "predicted_category", "text"]].copy()
sample_to_save["likely_reason"] = sample_to_save.apply(
    lambda r: guess_reason(
        {"cleaned_text": basic_clean(r["text"]), "actual_category": r["actual_category"], "predicted_category": r["predicted_category"]}
    ),
    axis=1,
)
error_report_path = REPORTS_DIR / "error_analysis_examples.csv"
sample_to_save.to_csv(error_report_path, index=False)
print("\nSaved error examples:", error_report_path)

# try some new products
print("\n=== 7) TEST 3 NEW PRODUCT DESCRIPTIONS ===")

new_products = [
    "Apple iPhone 15 Pro Max 256GB 5G smartphone with A17 chip and OLED display",
    "Men's cotton casual slim fit shirt, full sleeves, blue, size large",
    "Non-stick aluminum cooking pan with glass lid for kitchen use",
]

new_cleaned = [basic_clean(text) for text in new_products]
new_tfidf = vectorizer.transform(new_cleaned)
new_predictions = model.predict(new_tfidf)

for text, pred in zip(new_products, new_predictions):
    print("\nInput:     ", text)
    print("Predicted: ", pred)
