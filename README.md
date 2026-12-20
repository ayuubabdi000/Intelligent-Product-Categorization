# Intelligent Product Categorization (NLP)

## Project Overview
This project is a simple NLP machine learning project. It predicts the category of a product from its title or description.

**Task type:** Text classification (multi-class)  
**Language:** English

Example:

- **Input:** `Samsung Galaxy S24 Ultra 256GB Smartphone`
- **Predicted category:** `Electronics`

## Why This Project Is Useful
In e-commerce websites, sellers often upload products and choose the category by hand. This can take time and cause mistakes. This project helps by suggesting the correct category automatically.

## Dataset
- **Dataset name:** E-commerce Text Classification
- **Source:** Kaggle (Saurabh Shahane)
- **Link:** https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Original source:** Gautam. (2019). *E commerce text dataset* (version 2) 



### Dataset Details (from inspection)
- **Total rows:** 50,425
- **Columns:** 2 (no header row in the original CSV)
  - `category` = product category (target label)
  - `text` = product title and description (input text)
- **Missing values:** 1 missing text row, 0 missing category rows
- **Duplicate rows (same category + text):** 22,643 (found during cleaning)
- **Categories (4):** Household, Books, Electronics, Clothing & Accessories

### After Cleaning
- **Rows after cleaning:** 27,781
- Removed: 1 empty/missing row and 22,643 duplicate rows
- Cleaned file saved as: `dataset/clean_ecommerceDataset.csv`

## Cleaning and Preprocessing
I did the cleaning and preprocessing in Python code.

### Cleaning steps
1. Loaded the original CSV file.
2. Gave the columns clear names: `category` and `text`.
3. Changed values to text and removed extra spaces.
4. Removed empty/missing rows.
5. Removed duplicate rows (same category + same text).
6. Saved the cleaned data to a new CSV file.

### Preprocessing steps
- Changed text to lowercase.
- Removed punctuation/symbols.
- Kept letters, numbers, and spaces.
- Removed extra spaces.

I kept numbers because product text often includes useful information like `256GB`, `55 inch`, or `S24`.

### Preprocessing choice compared
I compared one preprocessing choice:
- **Keep stopwords**
- **Remove stopwords** (NLTK English stopwords)

I also compared:
- **Unigrams** `(1,1)`
- **Unigrams + bigrams** `(1,2)`

## Train/Test Split and Leakage Prevention
To make the comparison fair:
- I removed duplicates before splitting.
- I used **one stratified train/test split** for all experiments.
- **Test size:** 20% (80% train / 20% test)
- **Random state:** 42
- I used the same split for every model.
- I fit TF-IDF on the **training data only**, then transformed the test data.

This helps prevent data leakage.

## Models Compared (3 Approaches)
I trained and compared these 3 models:

1. **TF-IDF + Multinomial Naive Bayes**
2. **TF-IDF + Logistic Regression**
3. **TF-IDF + Linear SVM (LinearSVC)**

All models used the same train/test split and the same evaluation process.

## Model Selection Rule
I selected the best model using the **highest macro F1-score**.

**Why macro F1?**  
The classes are not perfectly balanced, and macro F1 gives equal importance to each category.

## Results (Best Model)
The best model was:

- **Model:** Linear SVM (LinearSVC)
- **Preprocessing:** keep stopwords
- **TF-IDF:** unigrams `(1,1)`
- **Accuracy:** 0.9622
- **Macro Precision:** 0.9643
- **Macro Recall:** 0.9602
- **Macro F1:** 0.9622

### Comparison Table (Summary)
| Model | Preprocessing | N-grams | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Linear SVM | Keep stopwords | Unigrams (1,1) | 0.9622 | 0.9622 |
| Linear SVM | Remove stopwords | Unigrams (1,1) | 0.9613 | 0.9614 |
| Linear SVM | Remove stopwords | Unigrams + Bigrams (1,2) | 0.9599 | 0.9598 |
| Linear SVM | Keep stopwords | Unigrams + Bigrams (1,2) | 0.9593 | 0.9591 |
| Logistic Regression | Remove stopwords | Unigrams (1,1) | 0.9527 | 0.9528 |
| Logistic Regression | Keep stopwords | Unigrams (1,1) | 0.9525 | 0.9525 |
| Logistic Regression | Remove stopwords | Unigrams + Bigrams (1,2) | 0.9494 | 0.9493 |
| Logistic Regression | Keep stopwords | Unigrams + Bigrams (1,2) | 0.9478 | 0.9481 |
| Multinomial Naive Bayes | Remove stopwords | Unigrams (1,1) | 0.9268 | 0.9281 |
| Multinomial Naive Bayes | Remove stopwords | Unigrams + Bigrams (1,2) | 0.9206 | 0.9224 |
| Multinomial Naive Bayes | Keep stopwords | Unigrams (1,1) | 0.9188 | 0.9202 |
| Multinomial Naive Bayes | Keep stopwords | Unigrams + Bigrams (1,2) | 0.8962 | 0.8974 |

## Error Analysis (Short Summary)
The model worked well, but it still made some mistakes.

Common problems:
- **Short product text** does not give enough information.
- **Electronics and Household** products can look similar.
- **Books about home topics** can be confused because the text contains book words like *author* and *pages*.

The project includes 5 inspected wrong predictions in `reports/error_analysis_examples.csv`.

## Example Predictions (New Text)
These are example product descriptions (not copied from the dataset):

- `Samsung Galaxy S24 Ultra 256GB Smartphone` → **Electronics**
- `Men's cotton casual slim fit shirt, full sleeves, blue, size large` → **Clothing & Accessories**
- `Non-stick aluminum cooking pan with glass lid for kitchen use` → **Household**

## How to Run

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). Run every command from the project folder.

### 1. Install the dependencies

```bash
uv sync
```

### 2. Run the app

The trained model is already in `models/`, so you can start the app right away:

```bash
uv run streamlit run app.py
```

### 3. Reproduce the results

The cleaned dataset is included, so these commands work without downloading anything from Kaggle:

```bash
uv run python src/preprocessing.py    # show the preprocessing steps
uv run python src/tfidf_features.py   # compare TF-IDF settings
uv run python src/train.py            # train and compare the models
uv run python src/error_analysis.py   # inspect wrong predictions
uv run python src/save_models.py      # save the best model
```

The NLTK stopword list is downloaded automatically on the first run.

### 4. Rebuild the cleaned dataset (optional)

The raw file is not in this repository. Download it from the Kaggle link above, save it as `dataset/ecommerceDataset.csv`, then run:

```bash
uv run python src/inspection.py
uv run python src/prepare_data.py
```

## Project Structure
```text
intellegent_product_categorization/
├── dataset/
│   └── clean_ecommerceDataset.csv
├── models/
│   ├── tfidf_vectorizer.joblib
│   ├── product_category_model.joblib
│   └── model_metadata.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── best_model_classification_report.txt
│   ├── best_model_confusion_matrix.png
│   ├── best_model_info.txt
│   └── error_analysis_examples.csv
├── src/
│   ├── inspection.py
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── tfidf_features.py
│   ├── train.py
│   ├── error_analysis.py
│   ├── save_models.py
│   └── predict.py
├── app.py
├── project_paper.md
├── pyproject.toml
└── README.md
```
