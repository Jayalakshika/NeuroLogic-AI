# 🧠 NeuroLogic AI
### Neuro-Symbolic Healthcare Intelligence

An Explainable AI-based Healthcare Risk Prediction System combining Machine Learning, Rule-Based Reasoning, and SHAP Explainability.

## 📌 Project Overview

NeuroLogic AI is a research-oriented healthcare intelligence project designed to predict diabetes-related health risk using machine learning and predefined logical reasoning rules.

The system combines ML predictions with rule-based analysis to provide understandable insights into the factors influencing a prediction.

## 🎯 Objectives

- Predict diabetes-related risk using Machine Learning.
- Compare multiple ML algorithms.
- Integrate rule-based reasoning with ML predictions.
- Explain model predictions using SHAP.
- Develop an interactive Flask web application.
- Maintain prediction records and generate reports.

## 📊 Dataset

- Source: UCI Machine Learning Repository
- Dataset: CDC Diabetes Health Indicators
- Total Records: 253,680
- Input Features: 21
- Target: Diabetes_binary

Target classes:
- 0 – No diabetes
- 1 – Prediabetes or diabetes

## 🤖 Machine Learning Models

The following algorithms were implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

### Model Comparison

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 73.15% | 81.96% |
| Decision Tree | 70.40% | 80.61% |
| Random Forest | 75.54% | 82.14% |
| XGBoost | 72.32% | 82.69% |

Random Forest achieved the highest accuracy, while XGBoost achieved the highest ROC-AUC in the initial comparison.

## 🧩 Rule-Based Reasoning

The rule engine evaluates predefined health indicators:

- High Blood Pressure
- High Cholesterol
- BMI
- General Health
- Physical Activity

It calculates a rule-based risk score and categorizes it as Low, Moderate, or High.

## 🔍 Explainable AI

SHAP (SHapley Additive exPlanations) is used to understand feature contributions to model predictions.

This helps identify which health indicators influenced individual predictions.

## 🌐 Web Application

Developed using Flask with features including:

- Healthcare risk prediction
- ML and rule-based analysis
- Prediction explanations
- Dashboard
- Patient record history
- Patient search
- PDF report generation

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS
- JavaScript
- SQLite
- Git & GitHub

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Jayalakshika/NeuroLogic-AI.git
cd NeuroLogic-AI