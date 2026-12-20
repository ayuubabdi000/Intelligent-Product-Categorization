# Intelligent Product Categorization Using NLP

## Final Project Paper

### 1. Problem Statement and Motivation

E-commerce websites have many products uploaded by different sellers. Sellers usually write product names and descriptions themselves and select the product category manually.

This process takes time, and sometimes sellers choose the wrong category. This makes it harder to organize products properly.

In this project, I built a machine learning system that can automatically predict the correct category of a product using its title and description.

The main goal is to save sellers time and reduce mistakes when adding products to an e-commerce platform.

**Task type:** Multi-class text classification (4 categories)

**Language:** English

**Who can use this system?**

- Online sellers when uploading products.
- E-commerce teams managing product categories.
- Search and recommendation systems that need well-organized product data.

### 2. Dataset and Preprocessing

#### Dataset Source

For this project, I used the E-commerce Text Classification dataset from Kaggle.

- **Dataset:** E-commerce Text Classification
- **Author:** Saurabh Shahane
- **Link:** https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification

I used the original CSV file without changing it. All cleaning was done on a separate copy.

#### Dataset Structure

After inspecting the dataset, I found that it had two columns:

- `category`: The correct product category.
- `text`: Product title and description.

The dataset contained:

- Total rows: 50,425
- Total columns: 2
- Missing categories: 0
- Missing text: 1
- Total categories: 4

The four categories were:

| Category | Number of products |
|---|---:|
| Household | 19,313 |
| Books | 11,820 |
| Electronics | 10,621 |
| Clothing & Accessories | 8,671 |

#### Data Cleaning

Before training the models, I cleaned the dataset using Python.

I performed these steps:

1. Loaded the CSV file and gave names to the columns.
2. Converted the values to text and removed extra spaces.
3. Removed rows with missing or empty values.
4. Removed duplicate products.
5. Saved the cleaned data in a new CSV file.

**Cleaning results:**

| Description | Rows |
|---|---:|
| Original dataset | 50,425 |
| Missing/empty rows removed | 1 |
| Duplicate rows removed | 22,643 |
| Final cleaned dataset | 27,781 |

After cleaning, the categories were:

| Category | Products | Percentage |
|---|---:|---:|
| Household | 10,564 | 38.03% |
| Books | 6,235 | 22.44% |
| Clothing & Accessories | 5,674 | 20.42% |
| Electronics | 5,308 | 19.11% |

#### Text Preprocessing

I used simple text preprocessing to prepare the product descriptions.

The steps included:

- Converting all text to lowercase.
- Removing punctuation and special symbols.
- Keeping letters, numbers, and spaces.
- Removing unnecessary extra spaces.

I decided to keep numbers because they can contain useful product information, such as `256GB`, `55 inch`, and `S24`.

I also tested two options:

- Keeping stopwords.
- Removing English stopwords using NLTK.

Removing stopwords reduced the average number of words from 112.17 to 76.98 in the first 1,000 rows.

However, some stopwords, such as "not" and "no", can change the meaning of a sentence. Therefore, I tested both options.

#### Text Vectorization

Machine learning models cannot directly understand normal text. I used TF-IDF to convert product descriptions into numerical features.

I tested two settings:

- **Unigrams:** Using individual words.
- **Unigrams + Bigrams:** Using individual words and pairs of words.

This helped me compare which method worked better.

#### Training and Testing Split

I divided the cleaned dataset into two parts:

- 80% for training.
- 20% for testing.

I used `random_state=42` and stratified splitting to keep the category distribution similar in both sets.

The final split was:

- Training data: 22,224 rows.
- Testing data: 5,557 rows.

I also made sure that TF-IDF learned from the training data only. This helped prevent data leakage and made the evaluation fair.

### 3. Machine Learning Approaches

I trained and compared three traditional machine learning models. I also tested different preprocessing and TF-IDF settings, giving me 12 experiments in total.

#### Approach 1: Multinomial Naive Bayes

Naive Bayes is a simple machine learning algorithm commonly used for text classification.

It uses word information to calculate which category is most likely for a product.

I used it as my first baseline model because it is fast and simple.

#### Approach 2: Logistic Regression

Logistic Regression is another algorithm used for classification.

It learns which words are important for each category and uses that information to predict the correct class.

I used `max_iter=1000` to give the model enough iterations during training.

#### Approach 3: Linear SVM

Linear SVM is a machine learning algorithm that tries to find the best boundary between different categories.

It works well with text data, especially when using TF-IDF.

I included it because it is commonly used for text classification and often gives good results.

#### Why I Chose These Models

I selected these three models because:

- They are traditional machine learning algorithms.
- They work well with text data.
- They can run using CPU.
- They are not too complicated to understand.
- They allow a fair comparison of different approaches.

### 4. Results and Discussion

#### Evaluation Metrics

After training the models, I evaluated their performance using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Classification report
- Confusion matrix

I selected the best model using Macro F1-score.

I chose this metric because the dataset does not have exactly the same number of products in every category. Macro F1 gives equal importance to all four categories.

#### Model Comparison

The following table shows the actual results from my experiments.

| Model | Preprocessing | N-grams | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Linear SVM | Keep stopwords | Unigrams | **96.22%** | **96.22%** |
| Linear SVM | Remove stopwords | Unigrams | 96.13% | 96.14% |
| Linear SVM | Remove stopwords | Uni + Bigrams | 95.99% | 95.98% |
| Linear SVM | Keep stopwords | Uni + Bigrams | 95.93% | 95.91% |
| Logistic Regression | Remove stopwords | Unigrams | 95.27% | 95.28% |
| Logistic Regression | Keep stopwords | Unigrams | 95.25% | 95.25% |
| Logistic Regression | Remove stopwords | Uni + Bigrams | 94.94% | 94.93% |
| Logistic Regression | Keep stopwords | Uni + Bigrams | 94.78% | 94.81% |
| Naive Bayes | Remove stopwords | Unigrams | 92.68% | 92.81% |
| Naive Bayes | Remove stopwords | Uni + Bigrams | 92.06% | 92.24% |
| Naive Bayes | Keep stopwords | Unigrams | 91.88% | 92.02% |
| Naive Bayes | Keep stopwords | Uni + Bigrams | 89.62% | 89.74% |

#### Best Model

After comparing all experiments, **Linear SVM with TF-IDF, keeping stopwords and using unigrams** gave the best results.

Its performance was:

- Accuracy: 96.22%
- Macro Precision: 96.43%
- Macro Recall: 96.02%
- Macro F1-score: 96.22%

This means the model correctly classified most products and performed well across all four categories.

#### Results for Each Category

The best model gave these results:

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Books | 96.41% | 94.79% | 95.59% |
| Clothing & Accessories | 98.32% | 98.15% | 98.24% |
| Electronics | 95.78% | 93.97% | 94.87% |
| Household | 95.22% | 97.16% | 96.18% |

#### What I Learned from the Experiments

I noticed a few important things:

- Keeping stopwords gave slightly better results for Linear SVM.
- Adding bigrams increased the number of features but did not improve the results.
- Unigrams were enough for this dataset.
- Linear SVM performed better than Logistic Regression and Naive Bayes.

This shows that using a more complicated feature setup does not always give better results.

### 5. Error Analysis and Examples

Even though the model achieved 96.22% accuracy, it still made some mistakes.

I used the confusion matrix to understand where the model was having problems.

The most common mistakes were:

- Electronics predicted as Household: 49 products.
- Books predicted as Household: 41 products.
- Household predicted as Electronics: 26 products.
- Household predicted as Books: 24 products.

This shows that some products have similar descriptions, making them difficult to classify.

#### Five Examples of Wrong Predictions

**Example 1**

- Actual category: Electronics
- Predicted category: Household
- Product: Microtek Tuff Power Pro+ 650VA UPS.

The product description was short and did not contain many useful keywords.

**Example 2**

- Actual category: Household
- Predicted category: Books
- Product: Make Your Own Lampshades.

The description contained words related to books, even though the product was about home decoration.

**Example 3**

- Actual category: Electronics
- Predicted category: Household
- Product: Printer cart/stand with shelves and wheels.

The description contained words related to furniture, which confused the model.

**Example 4**

- Actual category: Electronics
- Predicted category: Household
- Product: Posing prop stool/chair.

The description looked more like a furniture product than an electronic product.

**Example 5**

- Actual category: Electronics
- Predicted category: Household
- Product: Bluewud entertainment center.

The description mostly contained words related to furniture and home decoration.

#### New Product Testing

I also tested the saved model using some new product descriptions that were not part of the original dataset.

The predictions were:

| Product | Predicted Category |
|---|---|
| Samsung Galaxy S24 Ultra 256GB Smartphone | Electronics |
| Men's cotton casual slim fit shirt | Clothing & Accessories |
| Non-stick aluminum cooking pan | Household |

All three predictions matched the expected categories.

### 6. Limitations and Lessons Learned

#### Limitations

My project has some limitations:

1. The model only supports four product categories.
2. Short product descriptions can be difficult to classify.
3. Some products have similar descriptions but belong to different categories.
4. TF-IDF mainly uses word patterns and does not fully understand the meaning of sentences.
5. Some categories in the dataset may contain incorrect or inconsistent labels.

#### Lessons Learned

During this project, I learned several things:

- Checking the dataset before training is very important.
- Removing duplicate data helps improve the quality of training.
- Data leakage must be avoided when training machine learning models.
- Simple machine learning models can give very good results.
- Adding more features does not always improve model performance.
- Looking at wrong predictions helps us understand the weaknesses of a model.

#### Future Improvements

In the future, I would like to improve the system by:

1. Allowing the model to suggest the top two possible categories when it is not sure.
2. Testing more text preprocessing methods, such as lemmatization.
3. Testing the model with newer product data from other sources.
