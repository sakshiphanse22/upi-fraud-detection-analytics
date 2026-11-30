
import os
import pandas as pd

# Get the main project directory
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build the correct dataset path
file_path = os.path.join(
    project_dir, "data", "upi_fraud_detection_dataset.csv"
)

print("Dataset path:", file_path)
print("File exists:", os.path.exists(file_path))

df = pd.read_csv(file_path)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nFraud Label Distribution:")
if "Fraudulent" in df.columns:
    print(df["Fraudulent"].value_counts(dropna=False))
else:
    print("Fraudulent column not found. Check the column names above.")

# Fraud score calculate


print("\nFraud Score Statistics:")
print(df.groupby("Fraudulent")["Fraud_Score"].describe())

print("\nTransaction Status Distribution:")
print(df["Transaction_Status"].value_counts())

print("\nTransaction Timestamp Range:")
print("Minimum:", df["Transaction_Timestamp"].min())
print("Maximum:", df["Transaction_Timestamp"].max())

print("\nData Types:")
print(df.dtypes)



print("\n--- Risk Score Analysis ---")

risk_columns = [
    "IP_Risk_Score",
    "Device_Risk_Score",
    "Location_Risk_Score"
]

print("\nAverage Risk Scores by Fraud Label:")
print(df.groupby("Fraudulent")[risk_columns].mean())

print("\nCorrelation with Fraud Label:")
print(df[risk_columns + ["Fraudulent"]].corr()["Fraudulent"])

print("\nFraud Rate by Transaction Type:")
print(df.groupby("Transaction_Type")["Fraudulent"].mean())

print("\nFraud Rate by Payment Mode:")
print(df.groupby("Payment_Mode")["Fraudulent"].mean())
