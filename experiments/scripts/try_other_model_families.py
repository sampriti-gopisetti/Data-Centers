"""Tests model families not yet tried on the ORIGINAL 16-feature dataset
(no new infrastructure features): LightGBM (another boosting
implementation), SVM-RBF (kernel method), MLP (small neural net), and
k-NN (distance-based) -- to check whether switching algorithms alone,
independent of the feature set, can beat the ~0.65 ROC-AUC ceiling already
hit by Logistic Regression / Random Forest / XGBoost / CatBoost.
Same split/features/preprocessor as the rest of this session's experiments."""
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

modeling_path = sys.argv[1]

df = pd.read_csv(modeling_path, dtype={"tract_id": str, "county_fips5": str})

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

models = {
    "LightGBM": LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, class_weight="balanced", random_state=42, verbosity=-1,
    ),
    "SVM (RBF kernel)": SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
    "MLP (small neural net)": MLPClassifier(
        hidden_layer_sizes=(32, 16), max_iter=500, early_stopping=True, random_state=42,
    ),
    "k-NN (k=25)": KNeighborsClassifier(n_neighbors=25),
}

rows = []
for name, clf in models.items():
    model = Pipeline([("preprocessing", preprocessor), ("classifier", clf)])
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "ROC-AUC": roc_auc_score(y_test, prob), "PR-AUC": average_precision_score(y_test, prob)})
    print(f"  done: {name}")

print()
print(pd.DataFrame(rows).set_index("Model").round(3).to_string())
print()
print("For reference, already-tried models on the same split:")
print("  Logistic Regression: ROC-AUC 0.607, PR-AUC 0.288 (report)")
print("  Random Forest:       ROC-AUC 0.646, PR-AUC 0.317 (report)")
print("  XGBoost:              ROC-AUC 0.650, PR-AUC 0.327 (this session, local repro)")
print("  CatBoost:              ROC-AUC 0.661, PR-AUC 0.338 (notebook)")
