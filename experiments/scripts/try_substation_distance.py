"""Tests whether adding 'distance to nearest electric substation' (HIFLD,
downloaded via download_substations.py) improves XGBoost ROC-AUC/PR-AUC,
on top of the already-confirmed highway-distance feature. Same split and
preprocessing approach as try_highway_distance.py."""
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
from scipy.spatial import cKDTree

modeling_path, tracts_shapefile, roads_shapefile, substations_csv = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
)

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
tract_points = gpd.GeoSeries(
    gpd.points_from_xy(tract_xy["x"], tract_xy["y"]), crs=5070
)

print("Loading highway distance (recomputed, same as try_highway_distance.py)...")
roads = gpd.read_file(roads_shapefile, columns=["geometry"]).to_crs(5070)
all_coords = []
for geom in roads.geometry:
    if geom is None:
        continue
    lines = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
    for line in lines:
        all_coords.append(np.array(line.coords))
road_points = np.vstack(all_coords)
road_tree = cKDTree(road_points)

tract_coords = tract_xy[["x", "y"]].to_numpy()
valid = ~np.isnan(tract_coords).any(axis=1)
hwy_dist_m = np.full(len(tract_coords), np.nan)
d, _ = road_tree.query(tract_coords[valid])
hwy_dist_m[valid] = d
df["dist_nearest_highway_km"] = hwy_dist_m / 1000.0

print("Loading substations...")
subs = pd.read_csv(substations_csv)
subs = subs.dropna(subset=["LATITUDE", "LONGITUDE"])
subs = subs[(subs["LATITUDE"].abs() > 0) & (subs["LONGITUDE"].abs() > 0)]
print(f"  {len(subs)} usable substation points")
subs_gdf = gpd.GeoDataFrame(
    subs, geometry=gpd.points_from_xy(subs["LONGITUDE"], subs["LATITUDE"]), crs=4326
).to_crs(5070)
sub_coords = np.column_stack([subs_gdf.geometry.x, subs_gdf.geometry.y])
sub_tree = cKDTree(sub_coords)

sub_dist_m = np.full(len(tract_coords), np.nan)
d2, _ = sub_tree.query(tract_coords[valid])
sub_dist_m[valid] = d2
df["dist_nearest_substation_km"] = sub_dist_m / 1000.0

print(df["dist_nearest_substation_km"].describe().round(2))
case_dist = df["dist_nearest_substation_km"][y == 1]
control_dist = df["dist_nearest_substation_km"][y == 0]
print("Median distance to nearest substation (km): case =", round(case_dist.median(), 2), " control =", round(control_dist.median(), 2))

for col in ["dist_nearest_highway_km", "dist_nearest_substation_km"]:
    X_train[col] = df[col].iloc[train_idx].values
    X_test[col] = df[col].iloc[test_idx].values


def make_preprocessor(extra_numeric):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features + extra_numeric),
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


configs = {
    "XGBoost (baseline, 16 features)": [],
    "XGBoost (+ highway distance)": ["dist_nearest_highway_km"],
    "XGBoost (+ substation distance)": ["dist_nearest_substation_km"],
    "XGBoost (+ highway + substation distance)": ["dist_nearest_highway_km", "dist_nearest_substation_km"],
}

rows = []
for name, extra in configs.items():
    cols = features + extra
    model = make_xgb(make_preprocessor(extra))
    model.fit(X_train[cols], y_train)
    prob = model.predict_proba(X_test[cols])[:, 1]
    rows.append({"Model": name, "ROC-AUC": roc_auc_score(y_test, prob), "PR-AUC": average_precision_score(y_test, prob)})

print()
print(pd.DataFrame(rows).set_index("Model").round(3).to_string())
