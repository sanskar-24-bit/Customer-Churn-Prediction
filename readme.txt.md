# 📊 Customer Churn Prediction

Predict whether a telecom customer is likely to **churn** (leave the service) using machine learning — complete with EDA, feature engineering, model comparison, SHAP explainability, and a live **Streamlit** web app for real-time predictions. 🚀

---

## 📌 Table of Contents

- [🧠 Overview](#-overview)
- [✨ Features](#-features)
- [🗂️ Dataset](#️-dataset)
- [🛠️ Tech Stack](#️-tech-stack)
- [📁 Project Structure](#-project-structure)
- [🔍 Workflow](#-workflow)
- [🤖 Model Performance](#-model-performance)
- [🔬 Model Explainability (SHAP)](#-model-explainability-shap)
- [⚙️ Installation](#️-installation)
- [▶️ Usage](#️-usage)
- [🖥️ App Preview](#️-app-preview)

---

## 🧠 Overview

Customer churn is one of the most critical problems for subscription-based businesses like telecom companies. Losing a customer costs far more than retaining one, so being able to **predict churn before it happens** allows a business to proactively intervene with offers, support, or retention strategies.

This project builds an end-to-end ML pipeline that:

1. Explores and cleans real-world telecom customer data 🧹
2. Engineers and encodes features for modeling 🧩
3. Trains and compares **3 classification models** ⚖️
4. Explains model decisions using **SHAP** 🔎
5. Deploys the best model as an **interactive Streamlit web app** 🌐

---

## ✨ Features

- 📊 Full **Exploratory Data Analysis (EDA)** with visualizations (bar plots, histograms, count plots, box plots, violin plots, correlation heatmap)
- 🧹 Data cleaning: handling missing values, type conversion, duplicate checks
- 🏷️ Encoding of categorical & binary features (Label + One-Hot Encoding)
- ⚖️ **Feature scaling** using `StandardScaler`
- 🤖 Three trained & tuned models:
  - Logistic Regression 📈
  - Random Forest 🌲
  - XGBoost ⚡
- 🔧 **Hyperparameter tuning** using `GridSearchCV` with cross-validation
- 📉 Evaluation via Accuracy, Precision, Recall, F1-score, ROC-AUC & Confusion Matrix
- 🔬 **Explainable AI** with SHAP (summary plots, waterfall plots, dependence plots)
- 🖥️ Interactive **Streamlit** web app for real-time churn prediction
- 💾 Model persistence using `joblib` (`.pkl` files) for deployment

---

## 🗂️ Dataset

The project uses the popular **Telco Customer Churn** dataset (`Telco_Customer_Churn.csv`), containing **7,043 customer records** and **21 attributes**, including:

| Category        | Features                                                                                                                                                  |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 👤 Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents`                                                                                                        |
| 📞 Services     | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| 📄 Account Info | `Contract`, `PaperlessBilling`, `PaymentMethod`, `tenure`                                                                                                 |
| 💰 Billing      | `MonthlyCharges`, `TotalCharges`                                                                                                                          |
| 🎯 Target       | `Churn` (Yes/No)                                                                                                                                          |

> ⚠️ Note: The dataset file itself is not included in this repo. Place `Telco_Customer_Churn.csv` in the project root before running the notebook, or source it from [Kaggle's Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

---

## 🛠️ Tech Stack

| Category             | Tools                 |
| -------------------- | --------------------- |
| 🐍 Language          | Python                |
| 📚 Data Handling     | Pandas, NumPy         |
| 📊 Visualization     | Matplotlib, Seaborn   |
| 🤖 Machine Learning  | Scikit-learn, XGBoost |
| 🔍 Explainability    | SHAP                  |
| 💾 Model Persistence | Joblib                |
| 🌐 Web App           | Streamlit             |

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── customer_churn_prediction.ipynb   # Main notebook: EDA, preprocessing, modeling, SHAP
├── app.py                             # Streamlit web app for live predictions
├── xgb_model.pkl                      # Trained XGBoost model (final/deployed model)
├── scaler.pkl                         # Fitted StandardScaler for numerical features
├── model_columns.pkl                  # Column order used during training (for inference)
├── requirements.txt                   # Project dependencies
└── README.md                          # Project documentation
```

---

## 🔍 Workflow

### 1️⃣ Exploratory Data Analysis (EDA) 📊

- Checked shape, data types, nulls, and duplicates
- Visualized churn distribution, tenure & monthly charges histograms
- Analyzed churn behavior across contract type, internet service, streaming services, payment method, and gender
- Built a correlation heatmap of numerical features

### 2️⃣ Data Cleaning & Preprocessing 🧹

- Dropped the non-predictive `customerID` column
- Converted `TotalCharges` to numeric (handling blank/invalid entries) and imputed missing values with the **median**
- Mapped the target `Churn` to binary (`Yes` → 1, `No` → 0)

### 3️⃣ Feature Engineering 🧩

- Label-encoded binary columns (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`)
- One-Hot Encoded multi-category columns (`MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaymentMethod`) using `pd.get_dummies(drop_first=True)`

### 4️⃣ Train-Test Split & Scaling ⚖️

- Stratified 80/20 train-test split to preserve churn class ratio
- Scaled `tenure`, `MonthlyCharges`, and `TotalCharges` using `StandardScaler`

### 5️⃣ Model Training & Tuning 🤖

- Trained **Logistic Regression**, **Random Forest**, and **XGBoost**
- Evaluated each with Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC
- Performed 5-fold cross-validation and `GridSearchCV` hyperparameter tuning for Logistic Regression and Random Forest

### 6️⃣ Model Explainability 🔬

- Used **SHAP TreeExplainer** on the XGBoost model to interpret feature contributions globally (summary plots) and for individual predictions (waterfall plot), plus a dependence plot for `MonthlyCharges`

### 7️⃣ Deployment 🚀

- Serialized the final model, scaler, and column schema with `joblib`
- Built a Streamlit UI (`app.py`) that takes customer details as input and returns a churn prediction with probability

---

## 🤖 Model Performance

| Model               | ROC-AUC | F1 Score | Precision | Recall |
| ------------------- | ------- | -------- | --------- | ------ |
| Logistic Regression | 0.84    | 0.64     | 0.52      | 0.84   |
| Random Forest       | 0.84    | 0.65     | 0.56      | 0.78   |
| **XGBoost** ⭐      | 0.84    | 0.57     | 0.65      | 0.51   |

**🏆 Chosen model for deployment: XGBoost**, offering the best balance of precision and overall predictive reliability, with an accuracy of ~80% on the test set. It's saved as `xgb_model.pkl` and powers the live Streamlit app.

> 📝 Note: Depending on the business goal, Logistic Regression's higher **recall** (better at catching actual churners) could be preferred over XGBoost's higher **precision** (fewer false alarms). This trade-off is worth revisiting based on retention campaign cost vs. missed-churn cost.

---

## 🔬 Model Explainability (SHAP)

To avoid a "black box" model, **SHAP (SHapley Additive exPlanations)** was used to interpret the XGBoost model:

- 📊 **Summary bar plot** — shows the most influential features overall (e.g., contract type, tenure, monthly charges)
- 🌈 **Summary dot plot** — shows how feature values (high/low) push predictions toward churn or retention
- 💧 **Waterfall plot** — breaks down a single prediction feature-by-feature
- 📉 **Dependence plot** — shows how `MonthlyCharges` interacts with churn risk

This makes the model's decisions transparent and business-friendly, not just accurate. ✅

---

## ⚙️ Installation

1. **Clone the repository**

```bash
git clone https://github.com/sanskar-24-bit/customer-churn-prediction.git
cd customer-churn-prediction
```

2. **Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### 🧪 Run the notebook (training & analysis)

```bash
jupyter notebook customer_churn_prediction.ipynb
```

This will run the EDA, preprocessing, model training, evaluation, and SHAP analysis, and generate the `.pkl` files needed for the app.

### 🌐 Run the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`) in your browser.

**How it works:**

1. Enter customer details (demographics, services subscribed, contract, billing info) 📝
2. Click **Predict** 🔮
3. Get an instant result: ✅ _Likely to Stay_ or ⚠️ _Likely to Churn_ — along with the churn probability percentage

---

## 🖥️ App Preview

The Streamlit app collects inputs such as:

- 👤 Gender, Senior Citizen status, Partner, Dependents
- 📅 Tenure (months)
- 📞 Phone & Internet services, Online Security, Backup, Device Protection, Tech Support
- 📺 Streaming TV & Movies
- 📃 Contract type, Paperless Billing, Payment Method
- 💵 Monthly & Total Charges

...and returns a real-time churn prediction with a probability score. 🎯

---
