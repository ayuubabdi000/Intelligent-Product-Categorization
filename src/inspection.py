import pandas as pd

CSV_FILE_PATH = "./dataset/ecommerceDataset.csv"

df = pd.read_csv(CSV_FILE_PATH, header=None, names=["category", "text"])
print(df.tail())


print(df.dtypes)


print("\n=== 3) SAMPLE ROWS ===")
preview = df.copy()
preview["text"] = preview["text"].fillna("").astype(str).str.slice(0, 120) + "..."
print(preview.head(5).to_string(index=False))


print("\n=== 4) MISSING VALUES ===")
print("NaN missing values per column:")
print(df.isnull().sum())

empty_category = df["category"].fillna("").astype(str).str.strip().eq("").sum()
empty_text = df["text"].fillna("").astype(str).str.strip().eq("").sum()

print("\nEmpty/blank values (after stripping spaces):")
print("Empty category:", empty_category)
print("Empty text:    ", empty_text)


print("\n=== 5) DUPLICATES ===")
exact_duplicates = df.duplicated(subset=["category", "text"]).sum()
text_only_duplicates = df.duplicated(subset=["text"]).sum()

print("Exact duplicate rows (same category + same text):", exact_duplicates)
print("Duplicate texts (same text value):               ", text_only_duplicates)
print("Total rows:                                      ", len(df))
print("Rows after removing exact duplicates would be:   ", len(df) - exact_duplicates)

# show one duplicate pair
if exact_duplicates > 0:
    duplicate_example = df[df.duplicated(subset=["category", "text"], keep=False)].head(2)
    print("\nExample of a duplicated row (first 120 chars):")
    example = duplicate_example.copy()
    example["text"] = example["text"].fillna("").astype(str).str.slice(0, 120) + "..."
    print(example.to_string(index=False))

print("\n=== 6) CATEGORY DISTRIBUTION ===")
category_counts = df["category"].value_counts(dropna=False)
category_percents = (df["category"].value_counts(normalize=True, dropna=False) * 100).round(2)

distribution = pd.DataFrame({
    "count": category_counts,
    "percent": category_percents,
})
print(distribution.to_string())
print("\nNumber of unique categories:", df["category"].nunique(dropna=False))


print("\n=== 7) TEXT LENGTH ===")
text_series = df["text"].fillna("").astype(str)
char_lengths = text_series.str.len()
word_lengths = text_series.str.split().str.len()

print("Character length (number of characters):")
print(char_lengths.describe().round(2).to_string())

print("\nWord length (number of words):")
print(word_lengths.describe().round(2).to_string())

very_short = (word_lengths < 5).sum()
print("\nRows with fewer than 5 words:", very_short)

if very_short > 0:
    print("\nExamples of very short texts:")
    short_examples = df.loc[word_lengths < 5, ["category", "text"]].head(5).copy()
    short_examples["text"] = short_examples["text"].fillna("").astype(str)
    print(short_examples.to_string(index=False))
