# AI Loan Approval Prediction System

# Project Overview

The AI Loan Approval Prediction System is a Machine Learning project developed using Python to predict whether a loan application will be approved or rejected based on applicant information. Multiple machine learning algorithms were trained, evaluated, and compared to select the best-performing model.


# Objectives

- Analyze the loan approval dataset.
- Perform data preprocessing and feature engineering.
- Train and compare multiple machine learning models.
- Select the best-performing model.
- Save the trained model for future predictions.


#  Dataset

Dataset Name:
Loan Approval Dataset

Features:

- Loan ID
- Number of Dependents
- Education
- Self Employed
- Annual Income
- Loan Amount
- Loan Term
- CIBIL Score
- Residential Assets Value
- Commercial Assets Value
- Luxury Assets Value
- Bank Asset Value
- Loan Status (Target)



# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib



# Machine Learning Workflow

1. Load Dataset
2. Exploratory Data Analysis (EDA)
3. Label Encoding
4. Feature Engineering
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Model Comparison
9. Top 3 Model Selection
10. Hyperparameter Tuning
11. Tuned Model Evaluation
12. Best Model Selection
13. Model Saving



#  Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost



#  Best Model

**XGBoost**

The XGBoost model achieved the highest testing accuracy and showed no significant overfitting compared to the other models.



# Project Structure

AI LOAN PREDICTION/
│
├── DATA/
│   └── loan_approval_dataset.csv
│
├── Excel/
│   ├── Model_Comparison.xlsx
│   ├── Hyperparameter_Tuning.xlsx
│   ├── Feature_Importance.xlsx
│   └── Relationship_Analysis.xlsx
│
├── graphs/
│   ├── loan distribution.png
│   ├── education distribution.png
│   ├── self employed distribution.png
│   ├── cibil score distribution.png
│   ├── cibil score vs loan status.png
│   ├── income vs loan amount.png
│   ├── correlation heatmap.png
│   └── feature importance.png
│
├── Models/
│   ├── loan_approval_model.pkl
│   ├── education_encoder.pkl
│   ├── self_employed_encoder.pkl
│   └── loan_status_encoder.pkl
│
├── Reports/
│   ├── 01_EDA_Report.docx
│   ├── 02_Model_Evaluation_Report.docx
│   ├── 03_Hyperparameter_Tuning_Report.docx
│   ├── 04_Feature_Importance_Report.docx
│   └── 05_Relationship_Analysis_Report.docx
│
├── loan_prediction.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore



# How to Run

1. Install the required libraries


pip install -r requirements.txt


2. Train the model

python loan_prediction.py


3. Run prediction


python predict.py



# Results

- Data preprocessing completed
- Feature engineering completed
- Multiple ML models compared
- Hyperparameter tuning performed
- Best model saved as `loan_approval_model.pkl`



# Future Improvements

- Django Web Integration
- User Authentication
- Database Integration
- Model Deployment on Cloud
- Real-Time Loan Prediction



# Developer

Neha Taware
Diploma in Computer Engineering
AI using python Internship Project