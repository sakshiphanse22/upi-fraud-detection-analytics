# UPI Fraud Detection & Risk Analysis

An end-to-end data analytics and machine learning project focused on analyzing UPI transactions, identifying fraud patterns, and predicting potentially fraudulent transactions using transaction and risk-related features.

## Project Overview

This project combines data analysis, SQL, Power BI, and machine learning to explore UPI transaction risks and build an experimental fraud prediction system.

The project includes:
- Exploratory Data Analysis (EDA) to understand transaction patterns.
- SQL queries for fraud and transaction analysis.
- Interactive Power BI dashboard for visualizing key insights.
- Streamlit dashboard with transaction filters and visualizations.
- Machine learning models for fraud prediction.
- Model comparison to evaluate baseline and risk-enhanced approaches.

## Dataset

- **Total Transactions:** 5,000
- **Features:** 14
- **Fraudulent Transactions:** 362
- **Legitimate Transactions:** 4,638
- **Fraud Rate:** 7.24%

The dataset contains transaction details such as amount, transaction type, city, device type, payment mode, timestamp, and risk scores.

## Technologies Used

| Category | Tools & Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Power BI |
| Database | MySQL, SQL |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

## Machine Learning Approach

Two approaches were evaluated:

**1. Baseline Models**
- Logistic Regression
- Random Forest

**2. Risk-Enhanced Models**
- Risk-Enhanced Logistic Regression
- Risk-Enhanced Random Forest

The risk-enhanced models use IP, device, and location risk scores alongside transaction features.

A chronological train-validation-test split was used to evaluate performance on later transactions. `Fraud_Score` was excluded from model inputs to avoid potential target leakage.

### Model Performance

The following results are from the held-out test set using the selected classification thresholds.

| Model | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Baseline Logistic Regression | 0.091 | 0.969 | 0.166 |
| Baseline Random Forest | 0.129 | 0.063 | 0.084 |
| Risk-Enhanced Logistic Regression | 0.446 | 0.844 | 0.584 |
| Risk-Enhanced Random Forest | 0.494 | 0.688 | 0.575 |

**Selected Model: Risk-Enhanced Logistic Regression**

It achieved the highest F1-score among the evaluated models, with a recall of approximately 84.4%.

The selected model uses a classification threshold of 0.60. On the test set, it identified 54 of 64 fraudulent transactions.

*Note: These are experimental results on the available dataset, not evidence of production-ready fraud detection. The provenance of the component risk scores has not been independently validated.*

## Dashboard Features

The interactive dashboard provides:

- Total transaction and fraud KPIs.
- Fraud distribution and fraud-rate analysis.
- City-wise risk analysis.
- Transaction type and payment mode analysis.
- Daily risk-score trends.
- Transaction filtering by city, amount, fraud status, and risk score.
- ML-based fraud probability prediction through an interactive input form.

<img width="940" height="440" alt="image" src="https://github.com/user-attachments/assets/3a8685e1-4b6c-4943-86a8-8aea2b621091" />
<img width="940" height="449" alt="image" src="https://github.com/user-attachments/assets/6814c9be-ed06-4c53-a90c-64e5e1a91d88" />
<img width="940" height="383" alt="image" src="https://github.com/user-attachments/assets/b2fb5f30-6598-400f-9628-31420c661d70" />
<img width="940" height="450" alt="image" src="https://github.com/user-attachments/assets/bf22cd45-0a2f-46dd-979e-bedf8ec57ca1" />
<img width="940" height="236" alt="image" src="https://github.com/user-attachments/assets/cba17a1d-7a99-4080-a950-b493baee30a9" />
<img width="940" height="589" alt="image" src="https://github.com/user-attachments/assets/fc8aa2da-fe57-48c8-b4b5-cea25071bca3" />
<img width="940" height="581" alt="image" src="https://github.com/user-attachments/assets/15510dd8-e09f-4ca9-9fe6-3f54746bb829" />
<img width="940" height="271" alt="image" src="https://github.com/user-attachments/assets/0cc0da54-c36f-4f36-9b51-35e56298edaa" />
<img width="940" height="604" alt="image" src="https://github.com/user-attachments/assets/f279b42d-6ae4-46ad-b29b-b41168c02f52" />
<img width="940" height="512" alt="image" src="https://github.com/user-attachments/assets/d0abf77f-8dd0-4e55-b9ac-7087d269583f" />
<img width="940" height="252" alt="image" src="https://github.com/user-attachments/assets/12b6b829-3fea-4d56-87cb-f3b53de69c38" />










## Project Structure

```text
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
```

## Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/sakshiphanse22/upi-fraud-detection-analytics.git
cd upi-fraud-detection-analytics
```

**2. Install dependencies**

```bash
pip install pandas numpy scikit-learn streamlit plotly joblib
```

**3. Run the dashboard**

```bash
python -m streamlit run python/streamlit_dashboard.py
```

The dashboard will open in your browser.

## Future Improvements

- Validate risk-score generation and data quality.
- Evaluate models on additional and more representative transaction data.
- Improve fraud detection while reducing false positives.
- Explore cloud-based deployment and scalable data processing.


## Author

**Sakshi Krishnadev Phanse**

- GitHub: [sakshiphanse22](https://github.com/sakshiphanse22)
