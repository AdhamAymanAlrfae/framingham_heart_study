# Framingham Heart Study - Coronary Heart Disease Prediction

A comprehensive machine learning project for predicting 10-year risk of Coronary Heart Disease (CHD) using the Framingham Heart Study dataset.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Methodology](#methodology)
- [Models](#models)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Experiment Tracking](#experiment-tracking)
- [Key Findings](#key-findings)
- [Future Improvements](#future-improvements)

## Overview

This project aims to predict the 10-year risk of coronary heart disease using various machine learning algorithms. The project addresses class imbalance using multiple resampling techniques and implements ensemble methods for improved prediction accuracy.

**Key Highlights:**
- Advanced feature engineering with 8 new derived features
- Multiple imbalance handling techniques (SMOTE, TomekLinks, SMOTEENN, etc.)
- Comprehensive model evaluation with W&B tracking
- 9 different ML algorithms with hyperparameter tuning
- Ensemble methods achieving 84%+ accuracy

## Dataset

**Source:** [Framingham Heart Study Dataset on Kaggle](https://www.kaggle.com/datasets/noeyislearning/framingham-heart-study)

The dataset contains demographic, behavioral, and medical risk factors from the Framingham Heart Study, a long-term cardiovascular study.

**Key Statistics:**
- Total samples: 4,240
- Features: 15 original features
- Target variable: `TenYearCHD` (binary classification)
- Class distribution: Highly imbalanced (~85% No CHD, ~15% CHD)

## Features

### Original Features
- **Demographic:** age, sex, education
- **Behavioral:** currentSmoker, cigsPerDay
- **Medical History:** BPMeds, prevalentStroke, prevalentHyp, diabetes
- **Medical Measurements:** totChol, sysBP, diaBP, BMI, heartRate, glucose

### Engineered Features
- `pulse_pressure`: Difference between systolic and diastolic BP
- `map`: Mean Arterial Pressure
- `age_totChol`: Interaction between age and cholesterol
- `bmi_category`: Categorical BMI groups (underweight, normal, overweight, obese)
- `age_group`: Age categories (young, middle, senior, elderly)
- `hyp_diabetes`: Interaction between hypertension and diabetes
- `age_smoking`: Interaction between age and smoking intensity
- `age_cholesterol`: Interaction between age and cholesterol

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Distribution analysis of all features
- Missing value analysis
- Correlation analysis
- Class imbalance visualization

### 2. Data Preprocessing

#### Missing Value Imputation Strategy:
- **Glucose:** KNN Imputer (n_neighbors=5) - due to skewness and outliers
- **Categorical features (BPMeds, education):** Most frequent strategy
- **Other numeric features:** Mean imputation

#### Preprocessing Pipelines:
- **Linear Models:** Standard scaling + One-hot encoding
- **Tree-based Models:** No scaling + One-hot encoding

### 3. Handling Class Imbalance

Multiple techniques implemented and compared:

#### Baseline Approach:
- Class weights (`class_weight='balanced'`)
- Scale position weight for XGBoost

#### Resampling Techniques:
- **Over-sampling:** SMOTE, ADASYN, RandomOverSampler
- **Under-sampling:** RandomUnderSampler, TomekLinks, NearMiss
- **Combined:** SMOTETomek, **SMOTEENN** (best performer)

### 4. Model Training & Hyperparameter Tuning

All models use:
- RandomizedSearchCV with 5-fold cross-validation
- Train/Validation/Test split (70/15/15)
- Comprehensive hyperparameter search space

## Models

| Model | Type | Key Parameters Tuned |
|-------|------|---------------------|
| Decision Tree | Tree-based | max_depth, min_samples_split, criterion |
| K-Nearest Neighbors | Distance-based | n_neighbors, weights |
| Logistic Regression | Linear | C, penalty, tol |
| Random Forest | Ensemble | n_estimators, max_depth, max_features |
| XGBoost | Gradient Boosting | n_estimators, learning_rate, max_depth |
| LightGBM | Gradient Boosting | n_estimators, num_leaves, learning_rate |
| CatBoost | Gradient Boosting | iterations, depth, learning_rate |
| Stacking Classifier | Meta-ensemble | Combines RF, LGBM, KNN, LogReg, CatBoost |
| Voting Classifier | Meta-ensemble | Soft voting with custom weights |

## Results

### Evaluation Metrics
- **Accuracy:** Overall prediction accuracy
- **ROC-AUC:** Area under the receiver operating characteristic curve
- **PR-AUC:** Precision-Recall area under curve (important for imbalanced data)
- **MCC:** Matthews Correlation Coefficient
- **F1-Score:** Harmonic mean of precision and recall
- **Precision & Recall:** For both CHD and No CHD classes

### Top 3 Performing Models

Based on 64 experiments tracked in W&B, here are the best balanced models (trade-off between accuracy, F1, and AUC):

| Rank | Model Name | Accuracy | F1-Score | ROC-AUC | Notes |
|------|------------|----------|----------|---------|-------|
| 1 | Logistic Regression + TomekLinks | **84.7%** | **0.802** | **0.745** | Very stable and balanced — high accuracy and solid AUC |
| 2 | Stacking Classifier + Class Weight | **84.3%** | **0.801** | **0.742** | Great overall performer; stacking gives robustness |
| 3 | Voting Classifier + Class Weight | **83.8%** | **0.807** | **0.733** | Best F1-score but slightly lower AUC/accuracy |

### Validation Results Summary

Results are tracked using Weights & Biases and exported to `wandb_export_val.csv`. The CSV contains **64 experiments** with detailed metrics for all models across different configurations.

**Key Insights:**
- View detailed comparison in `wandb_export_val.csv`
- Full W&B project: [framingham_heart_study_experiments](https://wandb.ai/adham_ayman/framingham_heart_study_experiments)
- Ensemble methods (Voting & Stacking) provide robust performance
- SMOTEENN and TomekLinks resampling techniques show improved minority class recall
- Logistic Regression surprisingly outperforms complex ensemble methods

### Visualizations

All model evaluation plots are available in the wandb in  `files/media/images` folder, including:
- Confusion matrices
- ROC curves

## Technologies Used

- **Python 3.8+**
- **Data Analysis:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine Learning:** scikit-learn, imbalanced-learn
- **Gradient Boosting:** XGBoost, LightGBM, CatBoost
- **Experiment Tracking:** Weights & Biases (wandb)

## Experiment Tracking

This project uses Weights & Biases for comprehensive experiment tracking:

```python
wandb.login()
wandb.init(project="framingham_heart_study_experiments")
```

All experiments are logged with:
- Hyperparameters
- Training/validation metrics
- Confusion matrices
- ROC curves
- Model artifacts

**Access Full Experiments:** [W&B Project Dashboard](https://wandb.ai/adham_ayman/framingham_heart_study_experiments)

## Key Findings

1. **Class Imbalance:** The dataset has significant class imbalance (~85-15 split)
2. **Resampling Impact:** SMOTEENN and TomekLinks improve minority class recall significantly
3. **Model Performance:** Logistic Regression with TomekLinks achieved the best overall balance
4. **Feature Engineering:** Derived features (pulse_pressure, MAP, interaction terms) improved model performance

## Future Improvements

- [ ] Implement deep learning approaches (Neural Networks)
- [ ] Implement model explainability (LIME, SHAP)
- [ ] Feature selection using SHAP and LIME values
- [ ] Deploy model as a web application
- [ ] Test on external validation datasets

## Contributors

Adham Alrefai - [alrfaeadham900@gmail.com](mailto:alrfaeadham900@gmail.com)

## Acknowledgments

- Framingham Heart Study for providing the dataset
- Kaggle community for dataset hosting
- scikit-learn and imbalanced-learn documentation
- Weights & Biases for experiment tracking tools

## 📧 Contact

For questions or feedback, please reach out:
- **Email:** alrfaeadham900@gmail.com
- **LinkedIn:** [Adham Alrefai](https://linkedin.com/in/adham-alrefai-b08929360)

---

**⭐ If you found this project helpful, please consider giving it a star!**