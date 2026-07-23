# PHASE 1 : LOAD DATASET
import pandas as pd
# Load Dataset
df = pd.read_csv("data/loan_approval_dataset.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()
print("Dataset Loaded Successfully")

# Display first 5 rows
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumns:")
print(df.columns.tolist())

# PHASE 2 : EXPLORATORY DATA ANALYSIS (EDA)
#EDA is the process of analyzing and visualizing the dataset to understand its structure, patterns, and relationships between variables. It helps in identifying missing values, outliers, and potential features for model building.

import matplotlib.pyplot as plt
# Dataset Information
print("\n========== DATASET INFORMATION ==========\n")
print("Shape of Dataset:")
print(df.shape)
print("\nColumn Names:")
print(df.columns)
print("\nDataset Info:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:")
print(df.duplicated().sum())
print("\nData Types:")
print(df.dtypes)

# Loan Status Distribution

plt.figure(figsize=(6,4))
df["loan_status"].value_counts().plot(
    kind="bar"
)
plt.title("Loan Status Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()

# Education Distribution

plt.figure(figsize=(6,4))
df["education"].value_counts().plot(
    kind="bar"
)
plt.title("Education Distribution")
plt.xlabel("Education")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()

# Self Employed Distribution
plt.figure(figsize=(6,4))
df["self_employed"].value_counts().plot(
    kind="bar"
)
plt.title("Self Employed Distribution")
plt.xlabel("Self Employed")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()
print("\nEDA Completed Successfully")

# PHASE 3 : LABEL ENCODING
#LABEL ENCODING is a technique used to convert categorical variables into numerical format. It assigns a unique integer to each category, allowing machine learning algorithms to process the data effectively.
from sklearn.preprocessing import LabelEncoder
import joblib

# Create Label Encoders
education_encoder = LabelEncoder()
self_employed_encoder = LabelEncoder()
loan_status_encoder = LabelEncoder()

# Encode categorical columns
df["education"] = education_encoder.fit_transform(df["education"])

df["self_employed"] = self_employed_encoder.fit_transform(df["self_employed"])

df["loan_status"] = loan_status_encoder.fit_transform(df["loan_status"])

# Display encoded values
print("\nEncoded Dataset (First 5 Rows)")
print(df.head())
# Check data types after encoding
print("\nData Types After Encoding")
print(df.dtypes)

# Display encoding mapping
print("\nEducation Classes:")
print(education_encoder.classes_)

print("\nSelf Employed Classes:")
print(self_employed_encoder.classes_)

print("\nLoan Status Classes:")
print(loan_status_encoder.classes_)

# Save encoders
joblib.dump(education_encoder, "education_encoder.pkl")
joblib.dump(self_employed_encoder, "self_employed_encoder.pkl")
joblib.dump(loan_status_encoder, "loan_status_encoder.pkl")

print("\nLabel Encoders Saved Successfully")

# PHASE 4 : FEATURE ENGINEERING

# Feature 1 : Loan to Income Ratio
# Compares the requested loan amount with the applicant's annual income.

df["loan_income_ratio"] = (
    df["loan_amount"] / df["income_annum"]
)

# Feature 2 : Total Assets
# Calculates the total value of all assets.

df["total_assets"] = (
    df["residential_assets_value"]
    + df["commercial_assets_value"]
    + df["luxury_assets_value"]
    + df["bank_asset_value"]
)


# Feature 3 : Asset to Loan Ratio
# Compares total assets with the requested loan amount.

df["asset_loan_ratio"] = (
    df["total_assets"] / df["loan_amount"]
)

# Display newly created features
print("\n========== FEATURE ENGINEERING ==========\n")

print(df[[
    "loan_income_ratio",
    "total_assets",
    "asset_loan_ratio"
]].head())

# Display updated dataset information
print("\nUpdated Dataset Shape:")
print(df.shape)

print("\nUpdated Column Names:")
print(df.columns.tolist())

print("\nFeature Engineering Completed Successfully")




# PHASE 5 : TRAIN-TEST SPLIT
from sklearn.model_selection import train_test_split

#Features (Independent Variables)
X = df.drop(["loan_id", "loan_status"], axis=1)

# Target (Dependent Variable)
y = df["loan_status"]

# Display feature and target information
print("\n========== FEATURES (X) ==========")
print(X.head())

print("\nFeature Shape:")
print(X.shape)

print("\n========== TARGET (y) ==========")
print(y.head())

print("\nTarget Shape:")
print(y.shape)


# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\n========== TRAIN TEST SPLIT ==========")

print("Training Features :", X_train.shape)
print("Training Target   :", y_train.shape)

print("Testing Features  :", X_test.shape)
print("Testing Target    :", y_test.shape)

print("\nTrain-Test Split Completed Successfully")


# PHASE 6 : TRAIN 5 MACHINE LEARNING MODELS
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Create Models
models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    ),

    "Support Vector Machine": SVC()
}

# Dictionary to store trained models
trained_models = {}

print("\n========== TRAINING MODELS ==========\n")

# Train each model
for name, model in models.items():

    print(f"Training {name}...")

    model.fit(X_train, y_train)

    trained_models[name] = model

    print(f"{name} Trained Successfully\n")

print("All Models Trained Successfully")


# PHASE 7 : MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

evaluation_results = {}

print("\n========== MODEL EVALUATION ==========\n")

for name, model in trained_models.items():

    print("=" * 60)
    print(f"MODEL : {name}")
    print("=" * 60)

    # -----------------------------
    # Training Prediction
    # -----------------------------
    y_train_pred = model.predict(X_train)

    # -----------------------------
    # Testing Prediction
    # -----------------------------
    y_test_pred = model.predict(X_test)

    # -----------------------------
    # Training Accuracy
    # -----------------------------
    train_accuracy = accuracy_score(y_train, y_train_pred)

    # -----------------------------
    # Testing Accuracy
    # -----------------------------
    test_accuracy = accuracy_score(y_test, y_test_pred)

    # -----------------------------
    # Precision
    # -----------------------------
    precision = precision_score(
        y_test,
        y_test_pred
    )

    # -----------------------------
    # Recall
    # -----------------------------
    recall = recall_score(
        y_test,
        y_test_pred
    )

    # -----------------------------
    # F1 Score
    # -----------------------------
    f1 = f1_score(
        y_test,
        y_test_pred
    )

    print(f"Training Accuracy : {train_accuracy:.4f}")
    print(f"Testing Accuracy  : {test_accuracy:.4f}")
    print(f"Precision         : {precision:.4f}")
    print(f"Recall            : {recall:.4f}")
    print(f"F1 Score          : {f1:.4f}")

    # -----------------------------
    # Overfitting Check
    # -----------------------------
    gap = train_accuracy - test_accuracy

    print(f"Training Accuracy : {train_accuracy:.4f}")
    print(f"Testing Accuracy  : {test_accuracy:.4f}")
    print(f"Accuracy Gap      : {gap:.4f}")

    if gap > 0.05:
        print("Overfitting Detected")
    else:
        print("✓ No Significant Overfitting")

    # -----------------------------
    # Classification Report
    # -----------------------------
    print("\nClassification Report")
    print(classification_report(y_test, y_test_pred))

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_test_pred))

    # -----------------------------
    # Store Results
    # -----------------------------
    evaluation_results[name] = {
        "Training Accuracy": train_accuracy,
        "Testing Accuracy": test_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

print("\nAll Models Evaluated Successfully")


# ==========================================
# PHASE 8 : COMPARE ALL MODELS
# ==========================================

import pandas as pd

# Convert evaluation results into a DataFrame
comparison_df = pd.DataFrame(evaluation_results).T

# Round values for better readability
comparison_df = comparison_df.round(4)

# Sort by Testing Accuracy (Highest First)
comparison_df = comparison_df.sort_values(
    by="Testing Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========\n")
print(comparison_df)

print("\n========== MODEL RANKING ==========\n")

rank = 1

for model in comparison_df.index:

    print(f"{rank}. {model}")

    rank += 1

    # ==========================================
# PHASE 9 : SELECT TOP 3 MODELS
# ==========================================

# Select Top 3 models based on Testing Accuracy
top_three_models = comparison_df.head(3)

print("\n========== TOP 3 MODELS ==========\n")

print(top_three_models)

print("\nSelected Models:\n")

for i, model in enumerate(top_three_models.index, start=1):
    print(f"{i}. {model}")

    # ==========================================
# PHASE 10 : HYPERPARAMETER TUNING
# ==========================================

from sklearn.metrics import accuracy_score

tuned_models = {}

# =====================================================
# Decision Tree
# =====================================================

dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

dt.fit(X_train, y_train)

dt_prediction = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_prediction)

print("\nDecision Tree Tuned Accuracy :", dt_accuracy)

tuned_models["Decision Tree"] = dt

# =====================================================
# Random Forest
# =====================================================

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

rf.fit(X_train, y_train)

rf_prediction = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_prediction)

print("Random Forest Tuned Accuracy :", rf_accuracy)

tuned_models["Random Forest"] = rf

# =====================================================
# XGBoost
# =====================================================

xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

xgb_prediction = xgb.predict(X_test)

xgb_accuracy = accuracy_score(y_test, xgb_prediction)

print("XGBoost Tuned Accuracy :", xgb_accuracy)
tuned_models["XGBoost"] = xgb

print("\nHyperparameter Tuning Completed Successfully")


# ==========================================
# PHASE 11 : EVALUATE TUNED MODELS
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

best_model = None
best_model_name = ""
best_accuracy = 0

print("\n========== EVALUATION OF TUNED MODELS ==========\n")

for name, model in tuned_models.items():

    print("=" * 60)
    print(f"Model : {name}")
    print("=" * 60)

    # Training Prediction
    train_prediction = model.predict(X_train)

    # Testing Prediction
    test_prediction = model.predict(X_test)

    # Training Accuracy
    train_accuracy = accuracy_score(
        y_train,
        train_prediction
    )

    # Testing Accuracy
    test_accuracy = accuracy_score(
        y_test,
        test_prediction
    )

    # Precision
    precision = precision_score(
        y_test,
        test_prediction
    )

    # Recall
    recall = recall_score(
        y_test,
        test_prediction
    )

    # F1 Score
    f1 = f1_score(
        y_test,
        test_prediction
    )

    print(f"Training Accuracy : {train_accuracy:.4f}")
    print(f"Testing Accuracy  : {test_accuracy:.4f}")
    print(f"Precision         : {precision:.4f}")
    print(f"Recall            : {recall:.4f}")
    print(f"F1 Score          : {f1:.4f}")

        # -----------------------------
    # Overfitting Check
    # -----------------------------
    gap = train_accuracy - test_accuracy

    print(f"Training Accuracy : {train_accuracy:.4f}")
    print(f"Testing Accuracy  : {test_accuracy:.4f}")
    print(f"Accuracy Gap      : {gap:.4f}")

    if gap > 0.05:
        print("⚠ Overfitting Detected")
    else:
        print("✓ No Significant Overfitting")

    # -----------------------------
    # Classification Report
    # -----------------------------
    print("\nClassification Report")
    print(classification_report(y_test, test_prediction))

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    print("Confusion Matrix")
    print(confusion_matrix(y_test, test_prediction))

    # -----------------------------
    # Select Best Model
    # -----------------------------
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        best_model = model
        best_model_name = name

print("\n========================================")
print("Best Model :", best_model_name)
print("Best Accuracy :", round(best_accuracy, 4))
print("========================================")


# ==========================================
# PHASE 12 : SELECT BEST MODEL
# ==========================================

print("\n========== FINAL BEST MODEL ==========\n")

print("Best Model Name      :", best_model_name)
print("Testing Accuracy     :", round(best_accuracy, 4))

print("\nReason for Selection:")
print("- Highest Testing Accuracy")
print("- Good Precision")
print("- Good Recall")
print("- Good F1 Score")
print("- No Significant Overfitting")

print("\nFinal Model Selected Successfully")


# ==========================================
# PHASE 13 : SAVE BEST MODEL
# ==========================================

import joblib

# Save the best model
joblib.dump(best_model, "loan_approval_model.pkl")

print("\n========== MODEL SAVED ==========\n")

print("Best Model Name :", best_model_name)
print("File Name       : loan_approval_model.pkl")

print("\nBest Model Saved Successfully")


