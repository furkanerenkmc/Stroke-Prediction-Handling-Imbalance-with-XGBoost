# Stroke Prediction: Handling Imbalance with XGBoost

This repository contains a binary classification project designed to predict stroke events using clinical and demographic patient data from the `healthcare-dataset-stroke-data`.

Since stroke events are relatively rare, the dataset suffers from a **severe class imbalance** (~95% non-stroke cases vs. ~5% stroke cases). This project specifically focuses on tackling this imbalance algorithmically using cost-sensitive learning via XGBoost, prioritizing patient recall.

---

## 🚀 Project Workflow & Architecture

### 1. Exploratory Data Analysis (EDA) & Cleaning
- **Missing Value Imputation:** Checked the data distribution and handled 201 missing values in the `bmi` column by replacing them with the **median** value to maintain robustness against outliers.
- **Categorical Feature Encoding:** - Mapped `gender` to binary values (`Male: 0`, `Female: 1`) and dropped the single row containing 'Other' to prevent formatting anomalies.
  - Applied **One-Hot Encoding** (`pd.get_dummies`) to multi-class variables such as `work_type`, `Residence_type`, and `smoking_status`.
- **Feature Scaling:** Applied `StandardScaler` to ensure the continuous variables are normalized before fitting the classifier.

### 2. Algorithmic Handling of Class Imbalance
Instead of generating artificial data via oversampling (which risks data leakage), this project implements **Cost-Sensitive Learning** by utilizing the **`scale_pos_weight`** hyperparameter in `XGBClassifier`. 

Based on the negative-to-positive class ratio, `scale_pos_weight` was mathematically tuned to **11**. This heavily penalizes the model's loss function for misclassifying actual stroke cases, optimizing the network for clinical safety.

### 3. Hyperparameter Tuning with GridSearchCV
To further boost performance and secure the best configuration, `GridSearchCV` was carried out with **5-Fold Cross-Validation**. 
- **Target Metric:** **`recall`** was explicitly selected as the scoring criterion. In healthcare modeling, minimizing False Negatives (missed stroke risks) takes absolute precedence over generic accuracy.
- **Tuned Parameters:** Explored variations of `n_estimators` [100, 200] and `max_depth` [6, 7, 8]. The optimal structure settled on `max_depth: 7` and `n_estimators: 100`.

---

## 📊 Evaluation Strategy & Results

Due to the heavy class skewness, standard accuracy is highly misleading. Therefore, the model's performance on the test set is thoroughly benchmarked via a detailed classification report focusing on Class 1 (Stroke):

| Metric | Score (Baseline XGBoost) | Score (GridSearchCV Optimized) |
| :--- | :---: | :---: |
| **Stroke Recall** | 0.12 | **0.26** |
| **Stroke Precision** | 0.25 | 0.11 |
| **Weighted F1-Score** | 0.92 | **0.94** |
| **Overall Accuracy** | 0.93 | 0.93 |

*Key Takeaway:* Hyperparameter optimization effectively **doubled the Recall rate (from 0.12 to 0.26)** for minority stroke cases, achieving a significantly higher **Weighted F1-Score of 0.94** across the entire dataset.

---

## 🛠️ Tech Stack & Dependencies
- **Language:** Python 3.13
- **Libraries:** Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / Anaconda Navigator
