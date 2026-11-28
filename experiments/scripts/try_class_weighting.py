"""Reproduces the notebook's XGBoost/CatBoost baseline, then re-trains both
with class weighting, to see the actual effect on precision/recall/F1/ROC-AUC/PR-AUC.
Mirrors DataCenter_Siting_ML.ipynb cells 0-9, 24, 39-41 exactly (same features,
same GroupShuffleSplit random_state=42, same preprocessor)."""
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

data_path = sys.argv[1]

df = pd.read_csv(data_path, dtype={"tract_id": str, "county_fips5": str})

numeric_features = [
    "median_hh_income", "median_home_value", "poverty_rate", "unemployment_rate",
    "pct_nh_black", "pct_nh_asian", "pct_hispanic", "pct_bachelors_plus",
    "pop_density_km2", "pct_developed", "pct_forest", "pct_agriculture",
    "tavg_norm_F", "pcp_norm_in", "ej_pm25", "ej_no2",
]
categorical_features = ["ruca_class"]
features = numeric_features + categorical_features

X = df[features].copy()
y = df["is_case"].astype(int)
df["state_fips"] = df["tract_id"].str[:2]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=df["state_fips"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])


def evaluate(name, pred, prob, rows):
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "PR-AUC": average_precision_score(y_test, prob),
    })


rows = []
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
spw = neg / pos
print(f"Train class counts: neg={neg}, pos={pos}, scale_pos_weight={spw:.3f}")

# --- XGBoost baseline (no weighting, matches notebook cell 24) ---
xgb_base = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
        random_state=42, n_jobs=-1, tree_method="hist",
    )),
])
xgb_base.fit(X_train, y_train)
evaluate("XGBoost (baseline, no weighting)", xgb_base.predict(X_test), xgb_base.predict_proba(X_test)[:, 1], rows)

# --- XGBoost with scale_pos_weight ---
xgb_weighted = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
        random_state=42, n_jobs=-1, tree_method="hist", scale_pos_weight=spw,
    )),
])
xgb_weighted.fit(X_train, y_train)
evaluate("XGBoost (scale_pos_weight)", xgb_weighted.predict(X_test), xgb_weighted.predict_proba(X_test)[:, 1], rows)

results = pd.DataFrame(rows).set_index("Model").round(3)
print()
print(results.to_string())
