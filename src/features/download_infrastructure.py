"""Fetches the raw infrastructure data that src/features/infrastructure.py
depends on. Run once with: python -m src.features.download_infrastructure

- Substations: ~79,687 HIFLD-sourced electric substation points, paginated
  2000 at a time from a public ArcGIS FeatureServer mirror, written to
  data/raw/infrastructure/substations.csv.
- Primary roads (Census TIGER/Line 2023 Interstates + US highways) are a
  plain zip download from Census, not paginated -- fetched the same way.

Both are current-day snapshots; see infrastructure.py's module docstring
for why that limits this data to current-day (not historical) use.
"""
from __future__ import annotations

import time
import zipfile

import pandas as pd
import requests

from src.utils import ROOT

RAW_DIR = ROOT / "data" / "raw" / "infrastructure"

SUBSTATIONS_URL = (
    "https://services1.arcgis.com/CD5mKowwN6nIaqd8/ArcGIS/rest/services/"
    "project_renewable_us_substations_2022/FeatureServer/10/query"
)
SUBSTATIONS_FIELDS = "LATITUDE,LONGITUDE,STATE,STATUS,MAX_VOLT"
SUBSTATIONS_PAGE_SIZE = 2000

ROADS_URL = "https://www2.census.gov/geo/tiger/TIGER2023/PRIMARYROADS/tl_2023_us_primaryroads.zip"


def download_substations() -> None:
    out_path = RAW_DIR / "substations.csv"
    if out_path.exists():
        print(f"  {out_path} already exists, skipping")
        return

    rows = []
    offset = 0
    while True:
        resp = requests.get(
            SUBSTATIONS_URL,
            params={
                "where": "1=1",
                "outFields": SUBSTATIONS_FIELDS,
                "f": "json",
                "resultOffset": offset,
                "resultRecordCount": SUBSTATIONS_PAGE_SIZE,
            },
            timeout=30,
        )
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if not features:
            break
        rows.extend(f["attributes"] for f in features)
        offset += len(features)
        print(f"  substations: fetched {offset} so far...")
        if len(features) < SUBSTATIONS_PAGE_SIZE:
            break
        time.sleep(0.2)

    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  wrote {len(rows)} substation records to {out_path}")


def download_primary_roads() -> None:
    out_dir = RAW_DIR / "primary_roads"
    out_dir.mkdir(parents=True, exist_ok=True)
    shp_path = out_dir / "tl_2023_us_primaryroads.shp"
    if shp_path.exists():
        print(f"  {shp_path} already exists, skipping")
        return

    zip_path = out_dir / "tl_2023_us_primaryroads.zip"
    resp = requests.get(ROADS_URL, timeout=120)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    zip_path.unlink()
    print(f"  wrote primary roads shapefile to {out_dir}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading primary roads (Census TIGER)...")
    download_primary_roads()
    print("Downloading substations (HIFLD mirror)...")
    download_substations()


if __name__ == "__main__":
    main()
