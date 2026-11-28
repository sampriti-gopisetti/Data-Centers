"""Tests whether adding a 'distance to nearest major highway' feature
(from Census TIGER Primary Roads: Interstates + US highways) improves
XGBoost ROC-AUC/PR-AUC over the existing 16-feature baseline.

Same split/features/preprocessor as DataCenter_Siting_ML.ipynb cells 0-9,
and the same tract centroids approach as try_spatial_and_stacking.py."""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

modeling_path, tracts_shapefile, roads_shapefile = sys.argv[1], sys.argv[2], sys.argv[3]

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

print("Loading tract centroids...")
tracts = gpd.read_file(tracts_shapefile, columns=["GEOID", "geometry"]).to_crs(5070)
tracts["x"] = tracts.geometry.centroid.x
tracts["y"] = tracts.geometry.centroid.y
centroids = tracts.set_index("GEOID")[["x", "y"]]

tract_xy = pd.DataFrame(index=df.index)
tract_xy["x"] = df["tract_id"].map(centroids["x"])
tract_xy["y"] = df["tract_id"].map(centroids["y"])

print("Loading primary roads (Interstates + US highways)...")
roads = gpd.read_file(roads_shapefile, columns=["geometry"]).to_crs(5070)
print(f"  {len(roads)} road segments")

# Sample dense vertices along each road line so a KD-tree nearest-neighbor
# search approximates true nearest-point-on-line distance without a full
# (slower) geometric nearest-line computation.
print("Sampling road vertices for nearest-neighbor search...")
all_coords = []
for geom in roads.geometry:
    if geom is None:
        continue
    lines = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
    for line in lines:
        coords = np.array(line.coords)
        all_coords.append(coords)
road_points = np.vstack(all_coords)
print(f"  {len(road_points)} vertices")

from scipy.spatial import cKDTree
road_tree = cKDTree(road_points)

tract_coords = tract_xy[["x", "y"]].to_numpy()
valid = ~np.isnan(tract_coords).any(axis=1)
dist_m = np.full(len(tract_coords), np.nan)
d, _ = road_tree.query(tract_coords[valid])
dist_m[valid] = d
df["dist_nearest_highway_km"] = dist_m / 1000.0

print("Missing highway distance:", df["dist_nearest_highway_km"].isna().sum(), "/", len(df))
print(df["dist_nearest_highway_km"].describe().round(2))

X_train["dist_nearest_highway_km"] = df["dist_nearest_highway_km"].iloc[train_idx].values
X_test["dist_nearest_highway_km"] = df["dist_nearest_highway_km"].iloc[test_idx].values

numeric_features_hwy = numeric_features + ["dist_nearest_highway_km"]

preprocessor_base = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])
preprocessor_hwy = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features_hwy),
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

xgb_hwy = make_xgb(preprocessor_hwy)
xgb_hwy.fit(X_train[features + ["dist_nearest_highway_km"]], y_train)
prob_h = xgb_hwy.predict_proba(X_test[features + ["dist_nearest_highway_km"]])[:, 1]
rows.append({"Model": "XGBoost (+ dist_nearest_highway_km)", "ROC-AUC": roc_auc_score(y_test, prob_h), "PR-AUC": average_precision_score(y_test, prob_h)})

print()
print(pd.DataFrame(rows).set_index("Model").round(3).to_string())

# Quick sanity check: is the new feature itself meaningfully different
# between case and control tracts?
case_dist = df["dist_nearest_highway_km"][y == 1]
control_dist = df["dist_nearest_highway_km"][y == 0]
print()
print("Median distance to nearest highway (km): case =", round(case_dist.median(), 2), " control =", round(control_dist.median(), 2))
