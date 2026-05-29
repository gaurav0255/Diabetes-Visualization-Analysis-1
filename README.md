# Diabetes Prediction Using Machine Learning

## Project Overview

This project focuses on predicting diabetes using Machine Learning algorithms on the Pima Indians Diabetes Dataset. The main objective is to analyze patient health data, perform exploratory data analysis (EDA), handle class imbalance using SMOTE, and build predictive models for diabetes classification.

The project compares the performance of three machine learning models:

* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier

---

# Dataset Information

The dataset contains medical diagnostic measurements of female patients.

## Features

| Feature                  | Description                                      |
| ------------------------ | ------------------------------------------------ |
| Pregnancies              | Number of pregnancies                            |
| Glucose                  | Plasma glucose concentration                     |
| BloodPressure            | Diastolic blood pressure                         |
| SkinThickness            | Triceps skin fold thickness                      |
| Insulin                  | 2-Hour serum insulin                             |
| BMI                      | Body Mass Index                                  |
| DiabetesPedigreeFunction | Diabetes hereditary score                        |
| Age                      | Age of patient                                   |
| Outcome                  | Target variable (0 = Non-Diabetic, 1 = Diabetic) |

* Total Records: 768
* Features: 8
* Target Column: Outcome

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* XGBoost

---

# Data Preprocessing

## Steps Performed

### 1. Data Understanding

* Checked dataset shape
* Verified data types
* Checked null values
* Checked duplicate records

### 2. Exploratory Data Analysis (EDA)

Various visualizations were performed to understand patterns in the dataset:

* Age distribution by diabetes outcome
* BMI distribution comparison
* Glucose distribution comparison
* Insulin distribution analysis
* Blood pressure analysis
* Scatter plots and regression plots
* Correlation heatmap
* Boxplots for outlier detection

---

# Key Insights from EDA

## Age

* Younger individuals are mostly non-diabetic.
* Diabetes risk increases with age.

## BMI

* Diabetic patients generally have higher BMI values.
* Obesity shows a strong relationship with diabetes.

## Glucose

* Glucose is the strongest predictor of diabetes.
* Diabetic patients show significantly higher glucose levels.

## Blood Pressure

* Blood pressure does not strongly differentiate diabetic and non-diabetic patients.

## Correlation Analysis

Important correlations observed:

| Feature | Correlation with Outcome |
| ------- | ------------------------ |
| Glucose | 0.47                     |
| BMI     | 0.29                     |
| Age     | 0.24                     |

Glucose showed the strongest positive correlation with diabetes outcome.

---

# Handling Imbalanced Data

The dataset was imbalanced:

| Class            | Count |
| ---------------- | ----- |
| Non-Diabetic (0) | 500   |
| Diabetic (1)     | 268   |

To solve this issue, SMOTE (Synthetic Minority Oversampling Technique) was applied to balance the classes.

After SMOTE:

| Class | Count |
| ----- | ----- |
| 0     | 393   |
| 1     | 393   |

---

# Feature Scaling

StandardScaler was used for feature standardization before model training.

Why scaling was used:

* Improves Logistic Regression performance
* Helps distance-based optimization
* Ensures all features are on similar scale

---

# Machine Learning Models

## 1. Logistic Regression

### Performance

| Metric              | Score  |
| ------------------- | ------ |
| Accuracy            | 76.62% |
| Precision (Class 1) | 0.58   |
| Recall (Class 1)    | 0.81   |
| F1-Score (Class 1)  | 0.68   |

### Observations

* High recall for diabetic patients
* Good baseline model
* Performs well after SMOTE balancing

---

## 2. Random Forest Classifier

### Hyperparameters Used

* n_estimators = 200
* max_depth = 6
* min_samples_split = 5
* min_samples_leaf = 2

### Performance

| Metric              | Score  |
| ------------------- | ------ |
| Accuracy            | 75.97% |
| Precision (Class 1) | 0.62   |
| Recall (Class 1)    | 0.80   |
| F1-Score (Class 1)  | 0.70   |

### Observations

* Better balance between precision and recall
* Handles nonlinear relationships effectively
* Reduced overfitting using depth control

---

## 3. XGBoost Classifier

### Hyperparameters Used

* n_estimators = 200
* max_depth = 5
* learning_rate = 0.1
* subsample = 0.8
* colsample_bytree = 0.8

### Performance

| Metric              | Score  |
| ------------------- | ------ |
| Accuracy            | 72.07% |
| Precision (Class 1) | 0.59   |
| Recall (Class 1)    | 0.67   |
| F1-Score (Class 1)  | 0.63   |

### Observations

* Performance was slightly lower than Random Forest
* More sensitive to hyperparameter tuning
* Can improve with advanced optimization

---

# Model Comparison

| Model               | Accuracy | Recall (Diabetic) | F1-Score |
| ------------------- | -------- | ----------------- | -------- |
| Logistic Regression | 76.62%   | 0.81              | 0.68     |
| Random Forest       | 75.97%   | 0.80              | 0.70     |
| XGBoost             | 72.07%   | 0.67              | 0.63     |

---

# Best Model

Random Forest performed best overall because:

* Balanced precision and recall
* Good generalization
* Better handling of nonlinear relationships
* Strong performance on imbalanced medical data

---

# Conclusion

This project demonstrates how machine learning can help predict diabetes using medical data.

Key takeaways:

* Glucose is the most important predictor.
* BMI and Age also contribute significantly.
* SMOTE improved model learning on minority class.
* Random Forest achieved the best overall performance.

The project highlights the importance of:

* Data preprocessing
* Exploratory data analysis
* Handling imbalanced datasets
* Proper model evaluation

---

# Future Improvements

Possible future enhancements:

* Hyperparameter tuning using GridSearchCV
* Feature engineering
* Cross-validation
* Ensemble methods
* Deep learning approaches
* Deployment using Flask or Streamlit

---

# Project Structure

```bash
├── diabetes.csv
├── diabetes_prediction.ipynb
├── README.md
└── requirements.txt
```

---

# How to Run the Project

## Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
```

## Run Jupyter Notebook

```bash
jupyter notebook
```

Open:

```bash
diabetes_prediction.ipynb
```

---

# Author

Gaurav Thakur

M.Sc. Mathematics
Aspiring Data Analyst / Data Scientist
