import pandas as pd

RAW_PATH = "dataset/ecommerceDataset.csv"
CLEAN_PATH = "dataset/clean_ecommerceDataset.csv"

# raw file has no header row
df = pd.read_csv(RAW_PATH, header=None, names=["category", "text"])

print("\n=== 1) INITIAL ANALYSIS ===")
print("Rows:", len(df))
print("Columns:", list(df.columns))

print("\nMissing values (NaN):")
print(df.isnull().sum().to_string())

empty_category = df["category"].fillna("").astype(str).str.strip().eq("")
empty_text = df["text"].fillna("").astype(str).str.strip().eq("")
print("\nBlank category rows:", empty_category.sum())
print("Blank text rows:    ", empty_text.sum())

exact_duplicates = df.duplicated(subset=["category", "text"]).sum()
print("Exact duplicate rows (same category + text):", exact_duplicates)

print("\nCategory distribution (before cleaning):")
print(df["category"].value_counts().to_string())

clean_df = df.copy()

clean_df["category"] = clean_df["category"].fillna("").astype(str).str.strip()
clean_df["text"] = clean_df["text"].fillna("").astype(str).str.strip()

# drop rows with empty category or text
non_empty_mask = (clean_df["category"] != "") & (clean_df["text"] != "")
removed_empty = len(clean_df) - non_empty_mask.sum()
clean_df = clean_df[non_empty_mask].copy()

# drop exact duplicates
before_dedup = len(clean_df)
clean_df = clean_df.drop_duplicates(subset=["category", "text"], keep="first").copy()
removed_duplicates = before_dedup - len(clean_df)

clean_df = clean_df.reset_index(drop=True)

print("\n=== 2) CLEANING SUMMARY ===")
print("Rows before cleaning:          ", len(df))
print("Rows removed (empty/missing):  ", removed_empty)
print("Rows removed (duplicates):     ", removed_duplicates)
print("Rows after cleaning:           ", len(clean_df))

print("\n=== 3) AFTER CLEANING (CATEGORY DISTRIBUTION) ===")
counts = clean_df["category"].value_counts()
percents = (clean_df["category"].value_counts(normalize=True) * 100).round(2)
summary = pd.DataFrame({"count": counts, "percent": percents})
print(summary.to_string())
print("\nNumber of unique categories:", clean_df["category"].nunique())

print("\n=== 4) SANITY CHECKS ===")
print("No missing category:", clean_df["category"].isnull().sum() == 0)
print("No missing text:    ", clean_df["text"].isnull().sum() == 0)
print("No blank category:  ", (clean_df["category"].str.strip() == "").sum() == 0)
print("No blank text:      ", (clean_df["text"].str.strip() == "").sum() == 0)
print("No exact duplicates:", clean_df.duplicated(subset=["category", "text"]).sum() == 0)

CLEAN_PATH = "dataset/clean_ecommerceDataset.csv"
clean_df.to_csv(CLEAN_PATH, index=False)
