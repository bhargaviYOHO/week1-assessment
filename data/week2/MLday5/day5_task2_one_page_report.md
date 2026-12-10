# Customer Churn Prediction — Final Report

## 1. Problem
Customer churn directly reduces recurring revenue and increases acquisition cost. The objective is to predict customers likely to churn so the retention team can intervene early with targeted offers.

## 2. Data
The dataset contains customer tenure, billing (`MonthlyCharges`, `TotalCharges`), contract type, payment method, internet tier, and churn labels. A 20% stratified test split was held out before modeling, and 4 domain features (`tenure_group`, `avg_spend_per_month`, `high_monthly_charge`, `service_count`) were engineered.

## 3. Method
Preprocessing used a `ColumnTransformer` with median imputation and `StandardScaler` for numeric features, plus most-frequent imputation and `OneHotEncoder` for categorical features. Models (`Logistic Regression`, `Random Forest`, `XGBoost`) were evaluated with 5-fold stratified cross-validation, imbalance handling, and threshold selection for high churner recall.

## 4. Results
- **Chosen Model:** Logistic Regression
- **Held-Out Test ROC-AUC:** 0.8251
- **Held-Out Test F1:** 0.5101
- **Confusion Matrix (rows = actual [No, Yes], cols = predicted [No, Yes]):** `[[816, 331], [59, 203]]`
- **Inference:** Saved serialized pipeline via `joblib` (`churn_model.joblib`) and built `predict_new.py` to output `predictions.csv` with churn probabilities.

## 5. Limitations
- Class imbalance creates a trade-off between catching more churners (recall) and avoiding false retention outreach (false positives).
- Performance depends on consistency between historical training schemas and incoming customer CSV columns.
- External factors such as competitor promotions or sudden service outages are not present in tabular account records.

## 6. Recommendations
- Prioritize proactive retention outreach on month-to-month and early-tenure customers with high monthly charges.
- Set the probability alert threshold based on campaign cost versus customer lifetime value.
- Schedule periodic retraining and monitor feature drift after deploying `predict_new.py`.