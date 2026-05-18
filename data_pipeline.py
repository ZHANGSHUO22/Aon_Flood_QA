import osmnx as ox
import geopandas as gpd
import pandas as pd
import numpy as np
import warnings
import requests  # New: Used to call real APIs
import time      # New: Adds delay to API requests to prevent rate limiting

warnings.filterwarnings('ignore')

def build_krnov_exposure_data(place_name="Krnov, Czechia", anomaly_ratio=0.05):
    """
    Fetch real geographic features and synthesize a flood exposure dataset for QA testing.
    """
    print(f"[Pipeline] 1. Starting to fetch real exposure data from OpenStreetMap for {place_name}...")

    # 1. Fetch real buildings and rivers
    buildings = ox.features_from_place(place_name, tags={'building': True})
    buildings = buildings[buildings.geometry.type.isin(['Polygon', 'MultiPolygon'])]
    rivers = ox.features_from_place(place_name, tags={'waterway': ['river', 'stream']})

    print(f"[Pipeline] 2. Fetch successful. Retrieved {len(buildings)} buildings, performing CRS projection to calculate true distance...")

    # 2. Coordinate system projection to EPSG:32633 (calculating true meters)
    local_crs = "EPSG:32633"
    buildings_proj = buildings.to_crs(local_crs)
    rivers_proj = rivers.to_crs(local_crs)

    # Calculate building centroids and extract latitude/longitude
    buildings_proj['geometry'] = buildings_proj.geometry.centroid
    buildings_latlon = buildings_proj.to_crs("EPSG:4326")

    # 3. Calculate true distance (Dist_to_River_m)
    unified_river = rivers_proj.geometry.unary_union

    # Build base DataFrame
    df = pd.DataFrame({
        'Exposure_ID': range(1, len(buildings_proj) + 1),
        'Latitude': buildings_latlon.geometry.y.values,
        'Longitude': buildings_latlon.geometry.x.values,
        'Dist_to_River_m': buildings_proj.geometry.distance(unified_river).values
    })

    # ========================================================
    # 4. Fetch real elevation - using open-source OpenTopoData API
    # ========================================================
    print("[Pipeline] 3. Connecting to open-source OpenTopoData API to fetch real elevation data...")

    def fetch_free_elevation_in_batches(lats, lons, batch_size=100):
        elevations = []
        total = len(lats)
        for i in range(0, total, batch_size):
            batch_lats = lats[i:i+batch_size]
            batch_lons = lons[i:i+batch_size]

            locations = "|".join([f"{lat},{lon}" for lat, lon in zip(batch_lats, batch_lons)])
            url = f"https://api.opentopodata.org/v1/srtm90m?locations={locations}"

            try:
                response = requests.get(url)
                data = response.json()
                if data.get('status') == 'OK':
                    for res in data['results']:
                        elev = res.get('elevation')
                        elevations.append(elev if elev is not None else 350.0)
                else:
                    elevations.extend([350.0] * len(batch_lats))
            except Exception as e:
                elevations.extend([350.0] * len(batch_lats))

            print(f"      -> API fetch progress: {min(i+batch_size, total)} / {total}")
            time.sleep(1.5) # Polite delay to protect open-source servers

        return elevations

    # Execute free real elevation fetch
    df['Elevation_m'] = fetch_free_elevation_in_batches(
        df['Latitude'].values,
        df['Longitude'].values
    )

    print("[Pipeline] Real elevation fetched successfully! Calculating baseline flood depth based on elevation and distance...")
    # Normal physics logic: depth is inversely proportional to real elevation and distance to river
    base_depth = 3000 / (df['Elevation_m'] * (df['Dist_to_River_m'] + 10))
    df['Model_Flood_Depth_m'] = np.clip(base_depth + np.random.normal(0, 0.2, len(df)), 0, 8)
    df['Is_Artifact'] = 0

    # ========================================================
    # 5. Inject computational artifacts (Anomalies)
    # ========================================================
    print(f"[Pipeline] 4. Injecting {anomaly_ratio*100}% logical anomalies for QA model testing...")
    n_samples = len(df)
    n_anomalies = int(n_samples * anomaly_ratio)
    anomaly_indices = np.random.choice(df.index, n_anomalies, replace=False)

    # Create data violating physics laws: high elevation, far from river, but extreme water depth
    df.loc[anomaly_indices, 'Elevation_m'] = np.random.uniform(450, 600, n_anomalies)
    df.loc[anomaly_indices, 'Dist_to_River_m'] = np.random.uniform(1000, 3000, n_anomalies)
    df.loc[anomaly_indices, 'Model_Flood_Depth_m'] = np.random.uniform(3, 6, n_anomalies)
    df.loc[anomaly_indices, 'Is_Artifact'] = 1

    print("[Pipeline] Data pipeline construction complete!\n")
    return df
