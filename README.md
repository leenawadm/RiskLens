# RiskLens: Explainable Credit Risk Scoring System

RiskLens predicts whether a loan applicant is likely to default, and explains **why** for every individual decision — built to mirror how a real credit risk team would actually evaluate and deploy a scoring model, not just chase accuracy on a leaderboard.

## Problem

Lenders need to decide, in seconds, whether to approve a loan. Get it wrong in either direction and it costs money: approve a defaulter and you lose the principal; reject a good borrower and you lose the interest income you would have earned. Most tutorial-style credit risk projects stop at "here's my accuracy score." RiskLens goes further: it optimizes the approval decision directly against portfolio profit, and explains every score with SHAP so the decision is auditable — which matters for a domain where "the model said no" is not an acceptable answer to a regulator or a customer.

## Dataset

[Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (Kaggle) — 32,581 loan applications with applicant demographics, income, employment history, credit history, and loan terms. Target: `loan_status` (0 = repaid, 1 = default). Base default rate: 21.8%.

## Methodology

**1. Data cleaning**
- Removed a handful of implausible records (ages 100+, employment history exceeding age)
- Imputed missing interest rates **within each loan grade** (rates are grade-dependent, so a global median would distort the signal)

**2. Feature engineering**
- `income_to_loan_ratio`, `credit_history_to_age_ratio` — ratios a credit analyst would actually reason with, on top of the raw fields

**3. Modeling**

| Model | AUC-ROC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.863 | 0.713 |
| Random Forest | 0.916 | 0.861 |
| XGBoost (no imbalance handling) | **0.949** | **0.903** |
| XGBoost + `scale_pos_weight` | 0.949 | 0.902 |
| XGBoost + SMOTE | 0.945 | 0.896 |

PR-AUC (not accuracy) was the selection metric throughout, since the target is imbalanced (~22% default rate) and accuracy rewards a model that just predicts "repaid" every time.

Plain XGBoost narrowly won on PR-AUC, but `scale_pos_weight` caught meaningfully more actual defaulters (recall 0.80 vs 0.72) for a near-identical PR-AUC — a trade-off worth knowing about even though PR-AUC picked the other model. Hyperparameters were tuned with a 20-iteration randomized search (3-fold CV, scored on PR-AUC), reaching a final test PR-AUC of **0.9035**.

**4. Business-cost threshold optimization**

The standard 0.5 probability cutoff has no economic meaning. RiskLens instead sweeps every threshold and computes actual portfolio profit using each loan's real amount and interest rate:
- Approve + repaid → profit = `loan_amount × interest_rate`
- Approve + default → loss = `loan_amount`
- Reject → RM0 (no loss, no gain)

| Strategy | Portfolio Profit |
|---|---|
| Approve everyone | –RM 10,669,536 |
| Default 0.5 threshold | RM 2,051,730 |
| **Optimized threshold (0.24)** | **RM 2,628,231** |

**+28.1% more profit than the naive 0.5 threshold. +124.6% vs. approving everyone.** This is the headline result — the model isn't just accurate, it's tuned to the thing the business actually cares about.

**5. Explainability**

SHAP (TreeExplainer) is used at two levels:
- **Global**: which features drive risk across the whole portfolio (loan grade, interest rate, income-to-loan ratio, and loan-percent-income dominate)
- **Local**: a waterfall plot for every individual applicant, showing exactly which factors pushed their score up or down — this is what makes a rejection explainable rather than a black box

## App

An interactive Streamlit app lets you enter an applicant's profile and get:
1. A default probability and risk tier (Low / Medium / High)
2. An Approve/Reject recommendation using the profit-optimized threshold
3. A live SHAP waterfall explaining that specific decision

### Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires `risklens_xgb_model.joblib`, `risklens_feature_columns.joblib`, and `risklens_optimal_threshold.joblib` (produced by the modeling notebooks) in the same folder as `app.py`.

## Project structure

```
risklens/
├── notebooks/
│   ├── 01_eda_baseline.ipynb          # cleaning, EDA, feature engineering, LR/RF baselines
│   └── 02_xgboost_shap.ipynb          # XGBoost, imbalance handling, threshold optimization, SHAP
├── app.py                             # Streamlit deployment
├── requirements.txt
├── risklens_xgb_model.joblib
├── risklens_feature_columns.joblib
├── risklens_optimal_threshold.joblib
└── README.md
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP · Streamlit

## Possible extensions

- Calibrate probabilities (Platt scaling / isotonic regression) before using them in the cost model
- Fairness audit across protected attributes (age, home ownership) to check for disparate impact
- Monitoring for feature/label drift if this were retrained on live data

---
Built by Leen Awad Hussein
