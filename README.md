UPI Fraud Detection & Risk Analysis

An end-to-end data analytics and machine learning project focused on analyzing UPI transactions, identifying fraud patterns, and predicting potentially fraudulent transactions using transaction and risk-related features.

Project Overview

This project combines data analysis, SQL, Power BI, and machine learning to explore UPI transaction risks and build an experimental fraud prediction system.

The project includes:

Exploratory Data Analysis (EDA) to understand transaction patterns.

SQL queries for fraud and transaction analysis.

Interactive Power BI dashboard for visualizing key insights.

Streamlit dashboard with transaction filters and visualizations.

Machine learning models for fraud prediction.

Model comparison to evaluate baseline and risk-enhanced approaches.

Dataset

Total Transactions: 5,000

Features: 14

Fraudulent Transactions: 362

Legitimate Transactions: 4,638

Fraud Rate: 7.24%

The dataset contains transaction details such as amount, transaction type, city, device type, payment mode, timestamp, and risk scores.

Technologies Used

Category

Tools & Technologies

Programming

Python

Data Analysis

Pandas, NumPy

Visualization

Plotly, Matplotlib, Power BI

Database

MySQL, SQL

Machine Learning

Scikit-learn

Dashboard

Streamlit

Model Storage

Joblib

Version Control

Git, GitHub

Machine Learning Approach

Two approaches were evaluated:

1. Baseline Models

Logistic Regression

Random Forest

2. Risk-Enhanced Models

Risk-Enhanced Logistic Regression

Risk-Enhanced Random Forest

The risk-enhanced models use IP, device, and location risk scores alongside transaction features.

A chronological train-validation-test split was used to evaluate performance on later transactions. Fraud_Score was excluded from model inputs to avoid potential target leakage.

Model Performance

The following results are from the held-out test set using the selected classification thresholds.

Model

Precision

Recall

F1-Score

Baseline Logistic Regression

0.091

0.969

0.166

Baseline Random Forest

0.129

0.063

0.084

Risk-Enhanced Logistic Regression

0.446

0.844

0.584

Risk-Enhanced Random Forest

0.494

0.688

0.575

Selected Model: Risk-Enhanced Logistic Regression

It achieved the highest F1-score among the evaluated models, with a recall of approximately 84.4%.

The selected model uses a classification threshold of 0.60. On the test set, it identified 54 of 64 fraudulent transactions.

Note: These are experimental results on the available dataset, not evidence of production-ready fraud detection. The provenance of the component risk scores has not been independently validated.

Dashboard Features

The interactive dashboard provides:

Total transaction and fraud KPIs.

Fraud distribution and fraud-rate analysis.

City-wise risk analysis.

Transaction type and payment mode analysis.

Daily risk-score trends.

Transaction filtering by city, amount, fraud status, and risk score.

ML-based fraud probability prediction through an interactive input form.

Project Structure

UPI-Fraud-Detection-Risk-Analysis/
│
├── data/
│   └── upi_fraud_detection_dataset.csv
│
├── ML/
│   └── train_model.py
│
├── models/
│   ├── baseline_logistic_regression.pkl
│   ├── baseline_random_forest.pkl
│   ├── risk_enhanced_logistic_regression.pkl
│   ├── risk_enhanced_random_forest.pkl
│   └── model_comparison_results.csv
│
├── python/
│   ├── etl_to_mysql.py
│   ├── inspect_dataset.py
│   └── streamlit_dashboard.py
│
├── sql/
│   └── SQL analysis queries
│
├── powerbi/
│   └── Power BI dashboard
│
├── documents/
│
├── UPI Fraud dashboard.png
├── README.md
└── .gitignore

Installation & Setup

1. Clone the repository

git clone https://github.com/sakshiphanse22/upi-fraud-detection-analytics.git
cd upi-fraud-detection-analytics

2. Install dependencies

pip install pandas numpy scikit-learn streamlit plotly joblib

3. Run the dashboard

python -m streamlit run python/streamlit_dashboard.py

The dashboard will open in your browser.

Future Improvements

Validate risk-score generation and data quality.

Evaluate models on additional and more representative transaction data.

Improve fraud detection while reducing false positives.

Explore cloud-based deployment and scalable data processing.

Disclaimer

This is an educational portfolio project built for data analytics and machine learning practice. It is not connected to a live UPI payment system and should not be used for real-world financial decisions or fraud prevention.

Author

Sakshi Krishnadev Phanse

GitHub: sakshiphanse22

<img width="1600" height="792" alt="IMG-20260909-WA0000 (1)" src="https://github.com/user-attachments/assets/d6012203-6b93-4930-89ca-a37d7d3a3ef7" />
<img width="1600" height="740" alt="IMG-20260909-WA0001" src="https://github.com/user-attachments/assets/937190c1-aa96-4e1c-9097-e504e104a6b5" />
<img width="1600" height="626" alt="IMG-20260909-WA0002" src="https://github.com/user-attachments/assets/2a3a702f-9de7-4640-97b0-902464668619" />
<img width="1383" height="651" alt="IMG-20260909-WA0003" src="https://github.com/user-attachments/assets/6cf2e92f-3b85-4e14-85be-3fdda4992d63" />
<img width="1447" height="902" alt="IMG-20260909-WA0004" src="https://github.com/user-attachments/assets/54dc0834-5fb1-4c19-a92e-d1c644e53788" />
<img width="1338" height="590" alt="IMG-20260909-WA0005" src="https://github.com/user-attachments/assets/74c6e12a-5f52-40f5-9abc-554c0b44831e" />
<img width="1372" height="870" alt="IMG-20260909-WA0012" src="https://github.com/user-attachments/assets/4d80be2c-a41f-4d16-9d41-6e5149515cc3" />
<img width="1312" height="801" alt="IMG-20260909-WA0013" src="https://github.com/user-attachments/assets/bd419885-ead1-46ca-a98b-030dd1160bc4" />

