# 🛒 Customer Churn Prediction — E-Commerce

> Predict which customers are likely to churn using machine learning, with a live Streamlit dashboard for real-time business decisions.

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | **97%** |
| ROC-AUC | **0.98** |
| F1-Score | **93%** |
| CV ROC-AUC | **0.9944 ± 0.0056** |
| Overfitting | **None** (train-val gap: 0.0056) |

---

## 🎯 Problem Statement

E-commerce companies lose significant revenue every year due to customer churn. Retaining an existing customer is **5x cheaper** than acquiring a new one. This project builds a machine learning pipeline to:

- Predict which customers are likely to stop purchasing
- Identify the key reasons behind churn using SHAP explainability
- Segment customers into High / Medium / Low risk groups
- Quantify revenue at risk per segment
- Provide a business-ready dashboard for non-technical stakeholders

---

## 🗂️ Dataset

| Property | Details |
|----------|---------|
| Source | [Kaggle — E-Commerce Customer Churn](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) |
| Rows | 5,630 customers |
| Features | 20 original + 10 engineered = 28 total |
| Target | `Churn` (1 = churned, 0 = retained) |
| Churn Rate | ~17% (class imbalance handled with SMOTE) |

---

## 🔧 Tech Stack

```
Python 3.x         — Core language
XGBoost            — Primary model
LightGBM           — Ensemble model
Scikit-learn       — Preprocessing, evaluation, cross-validation
Imbalanced-learn   — SMOTE for class imbalance
Optuna             — Hyperparameter tuning (50 trials)
SHAP               — Model explainability
Streamlit          — Interactive dashboard
Pandas / NumPy     — Data manipulation
Matplotlib / Seaborn — Visualizations
Joblib             — Model serialization
```

---

## ⚙️ ML Pipeline

```
Raw Data
   │
   ▼
Missing Value Imputation (median / mode)
   │
   ▼
Feature Engineering (10 new features)
   │
   ▼
Label Encoding (categorical → numeric)
   │
   ▼
Train / Test Split (80/20, stratified)
   │
   ▼
SMOTE (handle 17% class imbalance)
   │
   ▼
StandardScaler
   │
   ▼
XGBoost + Optuna Tuning (50 trials, 5-Fold CV)
   │
   ▼
Threshold Tuning (optimize F1)
   │
   ▼
SHAP Explainability
   │
   ▼
Business Segmentation + Revenue at Risk
   │
   ▼
Streamlit Dashboard
```

---

## 🧠 Feature Engineering

10 new features were engineered to capture e-commerce customer behavior:

| Feature | Formula | Business Logic |
|---------|---------|---------------|
| `spend_per_order` | CashbackAmount / (OrderCount + 1) | Average value per transaction |
| `loyalty_index` | Tenure × SatisfactionScore | Combined loyalty signal |
| `engagement_score` | Recency-based score | How recently active the customer is |
| `device_app_ratio` | Devices / (Addresses + 1) | Multi-device engagement |
| `recency_x_complain` | DaysSinceLastOrder × Complain | Inactive + unhappy = high risk |
| `high_spender` | CashbackAmount > 75th percentile | Premium customer flag |
| `low_satisfaction` | SatisfactionScore ≤ 2 | Dissatisfied customer flag |
| `coupon_order_ratio` | CouponUsed / (OrderCount + 1) | Discount dependency |
| `hike_x_cashback` | OrderAmountHike × CashbackAmount | Price sensitivity signal |
| `tenure_group` | Binned tenure (new/growing/established/loyal) | Customer lifecycle stage |

---

## 🤖 Models Compared

| Model | Accuracy | ROC-AUC | F1-Score |
|-------|----------|---------|---------|
| Logistic Regression (baseline) | ~85% | ~0.88 | ~78% |
| Random Forest | ~92% | ~0.95 | ~87% |
| LightGBM | ~94% | ~0.97 | ~89% |
| XGBoost (baseline) | ~93% | ~0.96 | ~88% |
| **XGBoost (Optuna tuned)** | **97%** | **0.98** | **93%** |

---

## 💡 Key Techniques

**SMOTE** — Synthetic Minority Oversampling Technique balances the 17% churn class without losing data

**Optuna Tuning** — 50 trials of Bayesian hyperparameter optimization beats GridSearchCV in speed and accuracy

**Threshold Tuning** — Default 0.5 cutoff is suboptimal; tuned threshold maximizes F1-Score on imbalanced data

**5-Fold Stratified CV** — Validates model stability (0.9944 ± 0.0056 ROC-AUC across folds)

**SHAP Explainability** — TreeExplainer produces global feature importance + local customer-level explanations

---

## 📈 SHAP Insights

Top churn drivers identified by SHAP:

1. **Tenure** — New customers churn far more than long-term ones
2. **Complain** — Customers who raised complaints have significantly higher churn risk
3. **SatisfactionScore** — Low scores (1-2) strongly predict churn
4. **DaySinceLastOrder** — Customers inactive for long periods are at high risk
5. **CashbackAmount** — Low cashback correlates with higher churn

---

## 🗃️ Project Structure

```
customer_churn_analysis_project/
│
├── E Commerce Dataset.xlsx      # Raw dataset (from Kaggle)
├── churn_model.pkl              # Trained XGBoost model
├── scaler.pkl                   # StandardScaler
├── feature_columns.pkl          # Feature list (28 features)
├── churn_predictions.csv        # Model predictions on test set
├── churn_with_clv.csv           # Predictions with CLV scores
├── test_customers.csv           # Sample test file
├── test_holdout.csv             # True holdout test set
├── app.py                       # Streamlit dashboard
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 🚀 How to Run

**1. Clone or download the project**

```bash
cd customer_churn_analysis_project
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch the dashboard**

```bash
streamlit run app.py
```

**4. Open in browser**

```
http://localhost:8501
```

---

## 📦 Requirements

```
pandas
numpy
xgboost
lightgbm
scikit-learn
imbalanced-learn
shap
optuna
streamlit
matplotlib
seaborn
joblib
openpyxl
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🖥️ Dashboard Features

**Page 1 — Dashboard**
- 5 KPI cards (total customers, churned, predicted, avg probability, revenue at risk)
- Risk segment bar charts (Low / Medium / High)
- Churn probability distribution plots
- Segment summary table with revenue at risk in ₹
- SHAP feature importance bar chart
- SHAP beeswarm plot (direction + magnitude)
- SHAP waterfall for highest risk customer

**Page 2 — Upload & Predict**
- Upload any CSV with customer data
- Instant predictions for every row
- Accuracy + F1 score vs actual churn (if Churn column included)
- Risk segment charts for uploaded data
- SHAP explainability for uploaded customers
- Color-coded prediction table (🟢 Low 🟡 Medium 🔴 High)
- Download predictions as CSV

---

## 💼 Business Impact

| Segment | Action |
|---------|--------|
| 🔴 High Risk (>70%) | Immediate retention offer — discount, loyalty points, personal outreach |
| 🟡 Medium Risk (40–70%) | Proactive engagement — push notifications, coupon codes |
| 🟢 Low Risk (<40%) | Standard retention — newsletters, reward programs |

Using this model instead of no intervention:
- Catches high-risk churners before they leave
- Reduces unnecessary discount spend on low-risk customers
- Prioritizes retention budget on highest CLV customers

---

## 👤 Author

**Nikhita Darshanala**
Data Science Project — Customer Churn Prediction
Built with Python · XGBoost · Streamlit · SHAP · Optuna
