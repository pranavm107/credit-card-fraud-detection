
# Credit Card Fraud Detection

A Machine Learning project designed to identify potentially fraudulent credit card transactions using anomaly detection and classification techniques.

## Project Overview

Credit card fraud is a major challenge in digital financial transactions. This project explores machine learning approaches to distinguish legitimate transactions from fraudulent activities.

The system will experiment with anomaly detection algorithms and an XGBoost classifier to identify suspicious transactions.

## Objectives

- Analyze credit card transaction data.
- Identify patterns in fraudulent transactions.
- Apply anomaly detection techniques.
- Develop an XGBoost classification model.
- Evaluate model performance using appropriate metrics.
- Build an interactive fraud detection dashboard.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- Streamlit

## Machine Learning Algorithms

- Isolation Forest
- Local Outlier Factor
- XGBoost

## Dataset

Credit Card Fraud Detection Dataset

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Note: Download the dataset separately and place
creditcard.csv inside the dataset directory.

The dataset is excluded from this repository.

## Project Structure

credit-card-fraud-detection/
├── dataset/
├── notebooks/
├── models/
├── src/
├── app/
├── requirements.txt
├── .gitignore
└── README.md

## Development Progress

- [x] Project setup
- [x] Dataset acquisition
- [x] Exploratory Data Analysis
- [x] Data preprocessing
- [x] Feature scaling
- [x] Class imbalance handling
- [x] Isolation Forest
- [x] Local Outlier Factor
- [x] XGBoost model development
- [x] Model optimization and hyperparameter tuning
- [x] Model comparison and evaluation
- [x] Final model validation and threshold calibration

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Streamlit Application

The project includes a Streamlit application that uses the optimized XGBoost model to classify credit card transactions.

### Run Locally

1. Activate the virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the application:
   ```bash
   streamlit run app/app.py
   ```
4. Open http://localhost:8501 in your browser.

### Application Features

- Bulk CSV transaction upload and validation (`Time`, `V1`–`V28`, `Amount`)
- Automatic removal of `Class` column before inference to prevent target leakage
- Downloadable predictions CSV with fraud probability and classification
- Sample testing with real legitimate and fraudulent transactions from the dataset
- Model inference using saved artifacts (`final_fraud_model.pkl`, `final_scaler.pkl`, `final_threshold.pkl`)

## Dashboard Analytics

- Interactive dashboard overview
- Transaction prediction distribution
- Model performance metrics
- Prediction history
- Downloadable prediction reports
- Session-based history management

## Author

Pranav Agneesh

GitHub: https://github.com/pranavm107

---

This project is developed as part of an AI/ML project.
