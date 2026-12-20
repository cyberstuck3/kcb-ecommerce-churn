# E-commerce Customer Churn Classification

This project compares four classification models (KNN, Naive Bayes, Random Forest, and SVM) for predicting which e-commerce customers will stop using the service (*churn*). It was built in R as a group project at Universitas Negeri Yogyakarta (2026).

## Problem

Winning a new customer costs far more than keeping an existing one. If a company can spot customers who are likely to churn early, it can act before they leave.

The data has two main problems:
- **Class imbalance.** There are about 2.6 non-churners for every churner, so a model tends to predict the majority class.
- **Data quality.** 14 columns have missing values, and several transaction variables have many outliers.

## Goals

1. Build a model that predicts whether a customer will churn.
2. Compare KNN, Naive Bayes, Random Forest, and SVM to find the best model.
3. Identify the factors that drive churn the most and turn them into business recommendations.

## Dataset

[`data/ecommerce_customer_churn_dataset.csv`](data/ecommerce_customer_churn_dataset.csv) is the *E-commerce Customer Churn Dataset* from Kaggle. It has 50,000 rows and 25 columns.

| Group | Variables |
|---|---|
| Demographics | Age, Gender, Country, City |
| User behavior | Login_Frequency, Session_Duration_Avg, Pages_Per_Session, Mobile_App_Usage |
| Transactions | Total_Purchases, Average_Order_Value, Lifetime_Value, Days_Since_Last_Purchase |
| Engagement | Email_Open_Rate, Social_Media_Engagement_Score, Product_Reviews_Written |
| Shopping habits | Cart_Abandonment_Rate, Wishlist_Items, Discount_Usage_Rate, Returns_Rate |
| Customer service | Customer_Service_Calls |
| Target | `Churned` (0 = stayed, 1 = churned) |

## Method

### 1. Exploratory data analysis
Target distribution, histograms of numeric variables, boxplots for outliers, a correlation matrix, and checks for missing values and duplicates. There are no duplicate rows.

### 2. Preprocessing
- **Cleaning.** Drop `City` because it has too many categories. Drop rows that contain NA (listwise deletion).
- **Feature engineering.** Add `Avg_Annual_Transactions = Total_Purchases / Membership_Years`.
- **Outliers.** Winsorize at the 5th and 95th percentiles.
- **Encoding.** One-hot encode categorical variables.
- **Scaling.** Min-max normalization, required for distance-based models such as KNN and SVM.
- **Split.** Stratified 70% train, 30% test (`set.seed(123)`).
- **Imbalance.** SMOTE (K = 5), applied **to the training set only** so the test set keeps the real class distribution.

### 3. Modeling and tuning

| Model | Tuning | Selected parameters |
|---|---|---|
| KNN | Error rate curve + 10-fold CV (AUC) | K = 3 |
| Naive Bayes | Bayesian optimization of Laplace smoothing (`fL`) and `adjust` | fL = 1, adjust ≈ 0.57 |
| Random Forest | Random search with 5-fold CV, ntree = 100 | best `mtry` (CV accuracy 91.92%) |
| SVM (RBF) | Grid search over σ × C with 5-fold CV (AUC), after dropping near-zero-variance features | σ = 0.05, C = 5 |

### 4. Evaluation
Confusion matrix, accuracy, precision, recall, F1-score, and ROC/AUC, all computed on the test set.

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| KNN (K=3) | 69.63% | 83.38% | 72.64% | 77.70% |
| Naive Bayes | 63.47% | 69.55% | 63.78% | 66.50% |
| **Random Forest** | **92.17%** | **93.79%** | **87.74%** | **90.67%** |
| SVM (RBF) | 84.39% | 75.69% | 62.95% | 68.73% |

**Random Forest is the best model.** It scores highest on all four metrics, including recall. Recall matters most for churn, because a churner the model misses (a false negative) is the most costly mistake for the business.

### Most important factors (Random Forest variable importance)

1. Customer_Service_Calls
2. Lifetime_Value
3. Cart_Abandonment_Rate
4. Age
5. Discount_Usage_Rate

In short, churn is driven mostly by customer service experience, how much a customer is worth to the business, friction at checkout, demographics, and price sensitivity.

### Business recommendations

- **Customer service.** Frequent calls to customer service signal dissatisfaction. Respond faster and resolve complaints better.
- **Loyalty.** Low-lifetime-value customers churn more often. Use rewards or membership programs to bring them back.
- **Checkout.** A high cart abandonment rate points to friction. Simplify checkout and send reminders about abandoned carts.
- **Segmentation.** Tailor marketing to age groups.
- **Promotions.** Offer personalized discounts instead of constant deep discounts.

## Repository structure

```
R/churn_knn_svm.R   EDA, preprocessing, KNN and SVM models
data/               dataset
```

## How to run

Set the repository root as the working directory in R/RStudio, then run:

```r
install.packages(c("ggplot2", "dplyr", "tidyr", "corrplot", "caret",
                   "smotefamily", "class", "pROC", "kernlab"))
source("R/churn_knn_svm.R")
```

## Team

Group project by Siti Faltipah Hayani (Random Forest), **Aifa Maladina Ulya** (preprocessing, KNN, SVM), and Alya Putri Medilasari (EDA, Naive Bayes).
