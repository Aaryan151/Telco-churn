import json
import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, recall_score
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1) Load and clean the data
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df = df.drop(columns=["customerID"])  # an ID tells the model nothing
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks become NaN
y = (df["Churn"] == "Yes").astype(int)  # Yes = 1, No = 0
X = df.drop(columns=["Churn"])

# 2) Split FIRST. The test set stays hidden until the very end.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3) Sort the columns: number columns and text columns (explicit loop)
num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
all_cols = list(X.columns)
cat_cols = []
for i in range(len(all_cols)):
    if all_cols[i] not in num_cols:
        cat_cols.append(all_cols[i])

# 4) A function that builds a fresh pipeline for any model
def make_pipe(model):
    num_part = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_part = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prep = ColumnTransformer([
        ("num", num_part, num_cols),
        ("cat", cat_part, cat_cols),
    ])
    return ImbPipeline([
        ("prep", prep),
        ("smote", SMOTE(random_state=42)),  # only runs on training data
        ("model", model),
    ])

# 5) Compare models with cross-validation (on TRAIN data only)
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
}
names = list(models.keys())
best_name = None
best_auc = 0.0
table = {}

for i in range(len(names)):
    name = names[i]
    scores = cross_validate(
        make_pipe(models[name]), X_train, y_train,
        cv=5, scoring=["recall", "roc_auc", "f1"]
    )
    recall = scores["test_recall"].mean()
    auc = scores["test_roc_auc"].mean()
    f1 = scores["test_f1"].mean()
    table[name] = {
        "recall": round(recall, 3),
        "roc_auc": round(auc, 3),
        "f1": round(f1, 3),
    }
    print(name, table[name])
    if auc > best_auc:
        best_auc = auc
        best_name = name

print("Best model:", best_name)

# 6) Train the best model on all training data, then test ONCE on hidden data
final_pipe = make_pipe(models[best_name])
final_pipe.fit(X_train, y_train)
pred = final_pipe.predict(X_test)
proba = final_pipe.predict_proba(X_test)[:, 1]
print(classification_report(y_test, pred))

# 7) Save the model and the numbers (you will use these in your README)
joblib.dump(final_pipe, "models/churn_pipeline.pkl")
result = {
    "best_model": best_name,
    "cv_comparison": table,
    "test_recall": round(recall_score(y_test, pred), 3),
    "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
}
with open("models/metrics.json", "w") as f:
    json.dump(result, f, indent=2)
print("Saved model and metrics.")