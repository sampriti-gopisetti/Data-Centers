"""Entry point for infrastructure-proximity features. Run with:
    python -m src.features.infrastructure

Computes, for every tract in the 50-states+DC universe (same universe as
`../../data/processed/reference/ejscreen_tract_clean_50states_dc.csv`), the
distance in km from the tract's centroid to the nearest major highway and
to the nearest electric substation. These two features closed a real gap
between our modeling feature set and what prior siting literature (Choi et
al. [8], Ancona et al. [9] in the report's Related Work) found to matter:
proximity to roads and to electrical infrastructure. Confirmed empirically
to raise XGBoost ROC-AUC from 0.650 to 0.679 on the cumulative dataset
(see experiments/scripts/try_highway_distance.py and
try_substation_distance.py for that validation).

Sources:
- Highways: Census TIGER/Line 2023 Primary Roads (Interstates + US
  highways), data/raw/infrastructure/primary_roads/ --
  https://www2.census.gov/geo/tiger/TIGER2023/PRIMARYROADS/
- Substations: HIFLD-sourced electric substations (79,687 points), public
  ArcGIS FeatureServer mirror, data/raw/infrastructure/substations.csv --
  see download_infrastructure.py for the fetch script.

Writes data/processed/reference/infrastructure_distance_all_tracts.csv.

NOTE: both sources are current-day snapshots. This table is only valid for
current-day comparisons (e.g. cumulative_modeling.csv). It should NOT be
joined into historical_modeling.csv without addressing the temporal
mismatch (today's roads/substations are not what existed at each site's
pre-construction year) -- that dataset is owned by a teammate; leave it
alone here.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.utils import ROOT

RAW_DIR = ROOT / "data" / "raw"
REFERENCE_DIR = ROOT / "data" / "processed" / "reference"
TRACTS_SHAPEFILE = RAW_DIR / "census_tracts" / "cb_2020_us_tract_500k.shp"
ROADS_SHAPEFILE = RAW_DIR / "infrastructure" / "primary_roads" / "tl_2023_us_primaryroads.shp"
SUBSTATIONS_CSV = RAW_DIR / "infrastructure" / "substations.csv"
UNIVERSE_CSV = REFERENCE_DIR / "ejscreen_tract_clean_50states_dc.csv"
OUT_CSV = REFERENCE_DIR / "infrastructure_distance_all_tracts.csv"

ALBERS_CRS = 5070  # meters, CONUS equal-area -- matches the CRS already used
                   # for tract centroids elsewhere in this project


def _tract_universe() -> pd.Index:
    """50-states+DC GEOIDs, same universe as the other reference tables."""
    universe = pd.read_csv(UNIVERSE_CSV, dtype={"GEOID": str}, usecols=["GEOID"])
    return pd.Index(universe["GEOID"].str.zfill(11).unique())


def _tract_centroids(universe: pd.Index) -> pd.DataFrame:
    tracts = gpd.read_file(TRACTS_SHAPEFILE, columns=["GEOID", "geometry"]).to_crs(ALBERS_CRS)
    tracts = tracts[tracts["GEOID"].isin(universe)].copy()
    tracts["x"] = tracts.geometry.centroid.x
    tracts["y"] = tracts.geometry.centroid.y
    return tracts.set_index("GEOID")[["x", "y"]]


def _nearest_distance_km(points_xy: np.ndarray, reference_tree: cKDTree) -> np.ndarray:
    valid = ~np.isnan(points_xy).any(axis=1)
    dist_m = np.full(len(points_xy), np.nan)
    d, _ = reference_tree.query(points_xy[valid])
    dist_m[valid] = d
    return dist_m / 1000.0


def _road_tree() -> cKDTree:
    """Sampled road vertices (approximates nearest-point-on-line distance)."""
    roads = gpd.read_file(ROADS_SHAPEFILE, columns=["geometry"]).to_crs(ALBERS_CRS)
    coords = []
    for geom in roads.geometry:
        if geom is None:
            continue
        lines = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
        for line in lines:
            coords.append(np.array(line.coords))
    return cKDTree(np.vstack(coords))


def _substation_tree() -> cKDTree:
    subs = pd.read_csv(SUBSTATIONS_CSV)
    subs = subs.dropna(subset=["LATITUDE", "LONGITUDE"])
    subs = subs[(subs["LATITUDE"].abs() > 0) & (subs["LONGITUDE"].abs() > 0)]
    subs_gdf = gpd.GeoDataFrame(
        subs, geometry=gpd.points_from_xy(subs["LONGITUDE"], subs["LATITUDE"]), crs=4326,
    ).to_crs(ALBERS_CRS)
    coords = np.column_stack([subs_gdf.geometry.x, subs_gdf.geometry.y])
    return cKDTree(coords)


def main() -> None:
    universe = _tract_universe()
    print(f"Tract universe: {len(universe)} tracts (50 states + DC)")

    centroids = _tract_centroids(universe)
    print(f"Centroids resolved: {len(centroids)} / {len(universe)}")

    print("Building highway (nearest-vertex) tree...")
    road_tree = _road_tree()
    print("Building substation tree...")
    sub_tree = _substation_tree()

    xy = centroids[["x", "y"]].to_numpy()
    out = pd.DataFrame(index=centroids.index)
    out["dist_nearest_highway_km"] = _nearest_distance_km(xy, road_tree)
    out["dist_nearest_substation_km"] = _nearest_distance_km(xy, sub_tree)

    # tracts in the universe that the shapefile didn't resolve a centroid for
    missing = universe.difference(out.index)
    if len(missing):
        out = out.reindex(universe)
        print(f"  {len(missing)} universe tracts missing a centroid (left as NaN)")

    out.index.name = "GEOID"
    out.reset_index().to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(out)} rows to {OUT_CSV}")
    print(out.describe().round(2))


if __name__ == "__main__":
    main()
