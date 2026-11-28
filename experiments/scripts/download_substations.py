"""Downloads the HIFLD-sourced electric substations point dataset (~79,687
records) from a public ArcGIS FeatureServer mirror, paginated 2000 records
at a time (the service's maxRecordCount), and writes a flat CSV of just the
fields needed for a distance feature.

Source: https://services1.arcgis.com/CD5mKowwN6nIaqd8/ArcGIS/rest/services/
project_renewable_us_substations_2022/FeatureServer/10 -- its own service
description identifies it as sourced from the Homeland Infrastructure
Foundation Level Database (HIFLD)."""
import sys
import time

import pandas as pd
import requests

out_path = sys.argv[1]

BASE = (
    "https://services1.arcgis.com/CD5mKowwN6nIaqd8/ArcGIS/rest/services/"
    "project_renewable_us_substations_2022/FeatureServer/10/query"
)
FIELDS = "LATITUDE,LONGITUDE,STATE,STATUS,MAX_VOLT"
PAGE_SIZE = 2000

rows = []
offset = 0
while True:
    resp = requests.get(
        BASE,
        params={
            "where": "1=1",
            "outFields": FIELDS,
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": PAGE_SIZE,
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    features = data.get("features", [])
    if not features:
        break
    rows.extend(f["attributes"] for f in features)
    offset += len(features)
    print(f"  fetched {offset} records so far...")
    if len(features) < PAGE_SIZE:
        break
    time.sleep(0.2)

df = pd.DataFrame(rows)
df.to_csv(out_path, index=False)
print(f"Wrote {len(df)} substation records to {out_path}")
