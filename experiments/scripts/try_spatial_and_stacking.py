"""Tests two concrete ROC-AUC levers on the real data/split:
1. A spatial-lag feature: distance (km) from each tract's centroid to the
   nearest data-center tract IN THE TRAINING SET ONLY (so test tracts never
   leak off each other, and training tracts never leak off themselves).
2. A stacked ensemble (LogReg + RF + XGBoost -> logistic meta-learner),
   using out-of-fold training predictions to fit the meta-learner so it
   never sees its own base models' in-sample fit.
Same features/split/preprocessor as DataCenter_Siting_ML.ipynb cells 0-9."""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

modeling_path, shapefile_path = sys.argv[1], sys.argv[2]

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
X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# ---------- 1. Spatial-lag feature ----------
print("Loading tract centroids...")
gdf = gpd.read_file(shapefile_path, columns=["GEOID", "geometry"])
gdf = gdf.to_crs(5070)  # meters, CONUS Albers equal-area
gdf["x"] = gdf.geometry.centroid.x
gdf["y"] = gdf.geometry.centroid.y
centroids = gdf.set_index("GEOID")[["x", "y"]]

tract_xy = df["tract_id"].map(centroids["x"]).rename("x").to_frame()
tract_xy["y"] = df["tract_id"].map(centroids["y"])
missing_xy = tract_xy.isna().any(axis=1).sum()
print(f"Tracts missing centroid (outside shapefile, e.g. PR): {missing_xy}")

train_case_xy = tract_xy.iloc[train_idx][y_train.values == 1].dropna().to_numpy()
print(f"Training data-center tracts used as reference points: {len(train_case_xy)}")

from scipy.spatial import cKDTree
tree = cKDTree(train_case_xy)


def nearest_dc_km(idx_slice, y_slice):
    xy = tract_xy.iloc[idx_slice].to_numpy()
    valid = ~np.isnan(xy).any(axis=1)
    dist_m = np.full(len(xy), np.nan)
    d, _ = tree.query(xy[valid], k=2)  # k=2 in case a point coincides with itself
    # use the smallest *nonzero* distance so a training case tract doesn't just find itself
    chosen = np.where(d[:, 0] > 0, d[:, 0], d[:, 1])
    dist_m[valid] = chosen
    return dist_m / 1000.0  # km


X_train["dist_nearest_dc_km"] = nearest_dc_km(train_idx, y_train)
X_test["dist_nearest_dc_km"] = nearest_dc_km(test_idx, y_test)
print("Missing distance (train/test):", X_train["dist_nearest_dc_km"].isna().sum(), X_test["dist_nearest_dc_km"].isna().sum())

numeric_features_spatial = numeric_features + ["dist_nearest_dc_km"]

preprocessor_base = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])
preprocessor_spatial = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features_spatial),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])


def make_xgb(preprocessor):
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
            random_state=42, n_jobs=-1, tree_method="hist",
        )),
    ])


rows = []

xgb_base = make_xgb(preprocessor_base)
xgb_base.fit(X_train[features], y_train)
prob = xgb_base.predict_proba(X_test[features])[:, 1]
rows.append({"Model": "XGBoost (baseline, 16 features)", "ROC-AUC": roc_auc_score(y_test, prob), "PR-AUC": average_precision_score(y_test, prob)})

xgb_spatial = make_xgb(preprocessor_spatial)
xgb_spatial.fit(X_train[features + ["dist_nearest_dc_km"]], y_train)
prob_s = xgb_spatial.predict_proba(X_test[features + ["dist_nearest_dc_km"]])[:, 1]
rows.append({"Model": "XGBoost (+ dist_nearest_dc_km)", "ROC-AUC": roc_auc_score(y_test, prob_s), "PR-AUC": average_precision_score(y_test, prob_s)})

# ---------- 2. Stacking ensemble ----------
print("Building stacked ensemble (out-of-fold meta-features)...")

base_models = {
    "logreg": Pipeline([("preprocessing", preprocessor_base), ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))]),
    "rf": Pipeline([("preprocessing", preprocessor_base), ("classifier", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1))]),
    "xgb": make_xgb(preprocessor_base),
}

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = pd.DataFrame(index=X_train.index, columns=base_models.keys(), dtype=float)

for name, model in base_models.items():
    for tr_i, val_i in kf.split(X_train[features], y_train):
        m = Pipeline(model.steps)  # clone-ish via re-instantiation of pipeline structure
        from sklearn.base import clone
        m = clone(model)
        m.fit(X_train[features].iloc[tr_i], y_train.iloc[tr_i])
        oof.iloc[val_i, oof.columns.get_loc(name)] = m.predict_proba(X_train[features].iloc[val_i])[:, 1]

meta = LogisticRegression(max_iter=1000)
meta.fit(oof, y_train)

test_meta_features = pd.DataFrame(index=X_test.index, columns=base_models.keys(), dtype=float)
for name, model in base_models.items():
    model.fit(X_train[features], y_train)
    test_meta_features[name] = model.predict_proba(X_test[features])[:, 1]

stacked_prob = meta.predict_proba(test_meta_features)[:, 1]
rows.append({"Model": "Stacked ensemble (LogReg+RF+XGBoost)", "ROC-AUC": roc_auc_score(y_test, stacked_prob), "PR-AUC": average_precision_score(y_test, stacked_prob)})

# simple average baseline for comparison
avg_prob = test_meta_features.mean(axis=1)
rows.append({"Model": "Simple average of 3 models", "ROC-AUC": roc_auc_score(y_test, avg_prob), "PR-AUC": average_precision_score(y_test, avg_prob)})

print()
print(pd.DataFrame(rows).set_index("Model").round(3).to_string())
