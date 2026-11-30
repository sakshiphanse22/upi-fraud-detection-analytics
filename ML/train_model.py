
import os
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------
# 1. Project paths
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "upi_fraud_detection_dataset.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------------
# 2. Load dataset
# -----------------------------------

df = pd.read_csv(DATA_PATH)

df["Transaction_Timestamp"] = pd.to_datetime(
    df["Transaction_Timestamp"], errors="coerce"
)

df = df.dropna(subset=["Transaction_Timestamp"]).copy()

df["Hour"] = df["Transaction_Timestamp"].dt.hour
df["Day"] = df["Transaction_Timestamp"].dt.dayofweek
df["Month"] = df["Transaction_Timestamp"].dt.month

df = df.sort_values("Transaction_Timestamp").reset_index(drop=True)

# -----------------------------------
# 3. Define feature sets
# -----------------------------------

numeric_features = [
    "Transaction_Amount_INR",
    "Hour",
    "Day",
    "Month"
]

categorical_features = [
    "Transaction_Type",
    "City",
    "Device_Type",
    "Payment_Mode"
]

baseline_features = numeric_features + categorical_features

risk_features = [
    "IP_Risk_Score",
    "Device_Risk_Score",
    "Location_Risk_Score"
]

feature_sets = {
    "Baseline": baseline_features,
    "Risk_Enhanced": baseline_features + risk_features
}

# -----------------------------------
# 4. Chronological data split
# -----------------------------------

total_records = len(df)

train_end = int(total_records * 0.70)
validation_end = int(total_records * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:validation_end]
test_df = df.iloc[validation_end:]

y_train = train_df["Fraudulent"].astype(int)
y_val = val_df["Fraudulent"].astype(int)
y_test = test_df["Fraudulent"].astype(int)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))

print("\nTraining fraud cases:", y_train.sum())
print("Validation fraud cases:", y_val.sum())
print("Testing fraud cases:", y_test.sum())

if (
    y_train.nunique() < 2
    or y_val.nunique() < 2
    or y_test.nunique() < 2
):
    raise ValueError(
        "Each dataset split must contain both fraud and legitimate cases."
    )

# -----------------------------------
# 5. Define ML algorithms
# -----------------------------------

models = {
    "Logistic_Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]

all_results = []

# -----------------------------------
# 6. Compare feature sets and models
# -----------------------------------

for feature_set_name, features in feature_sets.items():

    print("\n" + "=" * 65)
    print("FEATURE SET:", feature_set_name)
    print("=" * 65)

    numeric_cols = [
        col for col in numeric_features if col in features
    ]

    categorical_cols = [
        col for col in categorical_features if col in features
    ]

    # Check required columns
    missing_columns = [
        col for col in features if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_cols + risk_features
                if feature_set_name == "Risk_Enhanced"
                else numeric_cols
            ),
            (
                "cat",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_cols
            )
        ]
    )

    X_train = train_df[features]
    X_val = val_df[features]
    X_test = test_df[features]

    for model_name, classifier in models.items():

        print("\n" + "-" * 55)
        print("Model:", model_name)

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        # Train model
        pipeline.fit(X_train, y_train)

        # Validation probabilities
        val_probabilities = pipeline.predict_proba(X_val)[:, 1]

        best_threshold = None
        best_f1 = -1

        print("\nValidation threshold comparison:")

        for threshold in thresholds:

            val_predictions = (
                val_probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y_val, val_predictions, zero_division=0
            )

            recall = recall_score(
                y_val, val_predictions, zero_division=0
            )

            f1 = f1_score(
                y_val, val_predictions, zero_division=0
            )

            print(
                f"Threshold: {threshold:.1f} | "
                f"Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | "
                f"F1: {f1:.4f}"
            )

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        # Final test evaluation
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        precision = precision_score(
            y_test, test_predictions, zero_division=0
        )

        recall = recall_score(
            y_test, test_predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, test_predictions, zero_division=0
        )

        matrix = confusion_matrix(y_test, test_predictions)

        print("\nFINAL TEST RESULTS")
        print("Selected threshold:", best_threshold)
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))
        print("Confusion Matrix:\n", matrix)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                test_predictions,
                zero_division=0
            )
        )

        # Save each model separately
        filename = (
            feature_set_name.lower()
            + "_"
            + model_name.lower()
            + ".pkl"
        )

        model_path = os.path.join(MODEL_DIR, filename)

        joblib.dump(
            {
                "model": pipeline,
                "threshold": best_threshold,
                "feature_set": features
            },
            model_path
        )

        print("Saved:", model_path)

        all_results.append({
            "Feature_Set": feature_set_name,
            "Model": model_name,
            "Threshold": best_threshold,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "False_Positives": int(matrix[0, 1]),
            "Missed_Fraud": int(matrix[1, 0])
        })

# -----------------------------------
# 7. Final comparison table
# -----------------------------------

results_df = pd.DataFrame(all_results)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(
    results_df.sort_values(
        "F1_Score", ascending=False
    ).to_string(index=False)
)

results_path = os.path.join(
    MODEL_DIR, "model_comparison_results.csv"
)

results_df.to_csv(results_path, index=False)

print("\nComparison saved:", results_path)
print("\nAll model experiments completed successfully.")
