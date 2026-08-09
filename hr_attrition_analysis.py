"""
Workforce attrition analysis using the IBM synthetic HR dataset.

I use this script to show the same analysis and model comparison as the notebook.
The model is not meant for real employee decisions. Age, gender, and marital status
are not used as predictive features.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

DATA = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
df = pd.read_csv(DATA)
df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)

print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Overall attrition rate:", df["Attrition_Flag"].mean())

# Compare attrition rates across groups.
def rate_table(field):
    return (
        df.groupby(field)["Attrition_Flag"]
          .agg(["size", "sum", "mean"])
          .rename(columns={"size": "Employees", "sum": "Attritions", "mean": "Attrition_Rate"})
          .sort_values("Attrition_Rate", ascending=False)
    )


print("\nOvertime:")
print(rate_table("OverTime"))
print("\nBusiness Travel:")
print(rate_table("BusinessTravel"))
print("\nJob Role:")
print(rate_table("JobRole"))

# One simple chart from the descriptive analysis.
overtime = rate_table("OverTime").reset_index()
plt.figure(figsize=(7, 4))
plt.bar(overtime["OverTime"], overtime["Attrition_Rate"])
plt.ylabel("Attrition rate")
plt.title("Attrition Rate by Overtime")
plt.tight_layout()
plt.show()

# The predictive model uses job-related fields only.
model_features = [
    "BusinessTravel", "Department", "DistanceFromHome", "EnvironmentSatisfaction",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction", "MonthlyIncome",
    "NumCompaniesWorked", "OverTime", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager"
]

X = df[model_features]
y = df["Attrition_Flag"]
cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

log = Pipeline([
    ("pre", pre),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
])
log.fit(X_train, y_train)
log_pred = log.predict(X_test)
log_prob = log.predict_proba(X_test)[:, 1]

rf = Pipeline([
    ("pre", pre),
    ("model", RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("\nLOGISTIC REGRESSION")
print(classification_report(y_test, log_pred))
print("ROC AUC:", roc_auc_score(y_test, log_prob))
print("Confusion matrix:\n", confusion_matrix(y_test, log_pred))

print("\nRANDOM FOREST")
print(classification_report(y_test, rf_pred))
print("ROC AUC:", roc_auc_score(y_test, rf_prob))
print("Confusion matrix:\n", confusion_matrix(y_test, rf_pred))

print("\nModel choice:")
print("I prefer logistic regression for this project because it finds many more attrition cases")
print("and also has the stronger ROC AUC. The random forest has higher accuracy, but much lower recall.")
