import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords

CLEAN_PATH = "dataset/clean_ecommerceDataset.csv"
df = pd.read_csv(CLEAN_PATH)

print("\n=== 1) LOAD CLEANED DATA ===")
print("Rows:   ", len(df))
print("Columns:", list(df.columns))
print("Category counts:")
print(df["category"].value_counts().to_string())


print("\n=== 2) SAMPLE RAW TEXTS ===")
samples = df["text"].fillna("").astype(str).head(3).tolist()
for i, text in enumerate(samples, start=1):
    short_text = text[:180] + ("..." if len(text) > 180 else "")
    print(f"\nSample {i}:")
    print(short_text)


def basic_clean(text: str) -> str:
    """Lowercase, remove symbols and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("\n=== 3) BASIC CLEANING EXAMPLES ===")
example_texts = [
    "Samsung Galaxy S24 Ultra 256GB Smartphone",
    "SAF 'Floral' Framed Painting (Wood, 30 inch x 10 inch, Special Effect UV Print Textured, SAO297)",
    "Win $500 NOW!!! FREE Gift-Pack",
]

for text in example_texts:
    print("\nBefore:", text)
    print("After: ", basic_clean(text))

print("\n=== 4) STOPWORD INFO (NLTK) ===")
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))
print("Number of stopwords in NLTK English list:", len(stop_words))
print("Is 'the' a stopword?:", "the" in stop_words)
print("Is 'and' a stopword?:", "and" in stop_words)
print("Is 'not' a stopword?:", "not" in stop_words)
print("Is 'no'  a stopword?:", "no" in stop_words)
print("Sample stopwords:", sorted(list(stop_words))[:20])


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords after basic cleaning."""
    tokens = text.split()
    kept_tokens = [token for token in tokens if token not in stop_words]
    return " ".join(kept_tokens)


print("\n=== 5) KEEP VS REMOVE STOPWORDS (EXAMPLES) ===")
for text in example_texts:
    cleaned = basic_clean(text)
    no_stop = remove_stopwords(cleaned)
    print("\nOriginal:          ", text)
    print("Cleaned (keep):    ", cleaned)
    print("Cleaned (no stop): ", no_stop)

negation_example = "This is not a leather wallet and has no battery"
negation_cleaned = basic_clean(negation_example)
negation_no_stop = remove_stopwords(negation_cleaned)

print("\nNegation example (for awareness):")
print("Original:          ", negation_example)
print("Cleaned (keep):    ", negation_cleaned)
print("Cleaned (no stop): ", negation_no_stop)

print("\n=== 6) EFFECT ON REAL CLEANED ROWS (SAMPLE) ===")
sample_df = df[["category", "text"]].head(5).copy()
sample_df["text_clean_keep_stopwords"] = sample_df["text"].fillna("").astype(str).apply(basic_clean)
sample_df["text_clean_no_stopwords"] = sample_df["text_clean_keep_stopwords"].apply(remove_stopwords)

sample_df["words_keep_stopwords"] = sample_df["text_clean_keep_stopwords"].str.split().str.len()
sample_df["words_no_stopwords"] = sample_df["text_clean_no_stopwords"].str.split().str.len()

for _, row in sample_df.iterrows():
    print("\nCategory:", row["category"])
    print("Keep stopwords (first 120 chars):", row["text_clean_keep_stopwords"][:120])
    print("No stopwords   (first 120 chars):", row["text_clean_no_stopwords"][:120])
    print("Word count keep/no-stop:", row["words_keep_stopwords"], "/", row["words_no_stopwords"])
print("\n=== 7) WORD-COUNT SUMMARY (FIRST 1000 ROWS) ===")
summary_df = df[["text"]].head(1000).copy()
summary_df["clean_keep"] = summary_df["text"].fillna("").astype(str).apply(basic_clean)
summary_df["clean_no_stop"] = summary_df["clean_keep"].apply(remove_stopwords)
summary_df["words_keep"] = summary_df["clean_keep"].str.split().str.len()
summary_df["words_no_stop"] = summary_df["clean_no_stop"].str.split().str.len()

print("Average words (keep stopwords):   ", round(summary_df["words_keep"].mean(), 2))
print("Average words (remove stopwords): ", round(summary_df["words_no_stop"].mean(), 2))
print("Average words removed:            ", round((summary_df["words_keep"] - summary_df["words_no_stop"]).mean(), 2))
