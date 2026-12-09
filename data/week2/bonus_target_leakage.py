import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Example churn dataset:
# churn = 1 -> customer cancelled subscription
# churn = 0 -> customer is still active
# cancelled_date -> populated ONLY when a customer cancels (target leakage!)
df = pd.DataFrame({
    "monthly_spend": [500, 1200, 400, 1500, 600, 1100, 450, 1400],
    "support_tickets": [4, 0, 5, 1, 3, 0, 4, 1],
    "has_cancelled_date": [1, 0, 1, 0, 1, 0, 1, 0],  # derived from cancelled_date
    "churn": [1, 0, 1, 0, 1, 0, 1, 0],
})

# Bad / Leaky features: includes information from 'cancelled_date'
X_leaky = df[["monthly_spend", "support_tickets", "has_cancelled_date"]]
y = df["churn"]

# Good / Clean features: only data available BEFORE churn happens
X_clean = df[["monthly_spend", "support_tickets"]]

X_tr_l, X_te_l, y_tr, y_te = train_test_split(
    X_leaky, y, test_size=0.25, random_state=42
)
X_tr_c, X_te_c, _, _ = train_test_split(
    X_clean, y, test_size=0.25, random_state=42
)

m_leaky = LogisticRegression(random_state=42).fit(X_tr_l, y_tr)
m_clean = LogisticRegression(random_state=42).fit(X_tr_c, y_tr)

print(
    "Leaky test accuracy (using cancelled_date signal):",
    accuracy_score(y_te, m_leaky.predict(X_te_l)),
)
print(
    "Clean test accuracy (without cancelled_date):",
    accuracy_score(y_te, m_clean.predict(X_te_c)),
)

print("\nExplanation:")
print(
    "1. A customer gets a 'cancelled_date' only after cancelling (or at the"
    " moment churn occurs), which is not available at prediction time for"
    " active users."
)
print(
    "2. The model learns a shortcut from 'cancelled_date' instead of real"
    " behavioral signals like usage drop or support tickets."
)
print(
    "3. In production, for a live customer whose future churn we want to"
    " predict, 'cancelled_date' is missing/null, so the model fails."
)