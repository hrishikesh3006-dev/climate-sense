"""
Build and enrich the India Climate Risk dataset for Linear Regression analysis.

Merges existing city coordinates & population from cities.json with real
observational Indian datasets in /home/hrishi/datasets/ when available:
  - cities_clean.csv          (accurate state/district names & altitude)
  - city_forest_clean.csv     (FSI forest cover % of geographical area)
  - final_ml_dataset_v3.csv   (observed temperature & rainfall records)
  - aqi_with_weather.csv      (observed AQI & weather records)
  - flood_history.csv         (historical district flood score)

Outputs:
  - cities.json               (cleaned & enriched 891 Indian cities)
  - climate_dataset.csv       (full feature + target matrix for regression)
"""

import json
import math
import os
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/home/hrishi/datasets"
CITIES_JSON = os.path.join(SCRIPT_DIR, "cities.json")
DATASET_CSV = os.path.join(SCRIPT_DIR, "climate_dataset.csv")

# Major Indian coastline reference points (lat, lon) for accurate coastal classification
COASTLINE_POINTS = [
    (23.03, 70.22), (22.47, 70.06), (21.64, 69.61), (20.90, 70.37), (20.71, 70.98),
    (21.76, 72.15), (21.17, 72.83), (20.42, 72.83), (19.07, 72.87), (18.64, 72.88),
    (16.99, 73.31), (15.49, 73.82), (14.81, 74.13), (13.34, 74.74), (12.91, 74.85),
    (11.87, 75.37), (11.25, 75.78), (9.93, 76.26),  (8.89, 76.61),  (8.52, 76.93),
    (8.08, 77.54),  (8.76, 78.13),  (9.28, 79.31),  (10.76, 79.84), (11.94, 79.81),
    (13.08, 80.27), (14.44, 80.17), (16.18, 81.13), (16.98, 82.25), (17.68, 83.22),
    (18.30, 83.89), (19.81, 85.83), (20.26, 86.67), (21.49, 87.07), (22.06, 88.07),
    (22.57, 88.36), (11.62, 92.73), (10.57, 72.64),
]

HIMALAYAN_STATES = {
    "Jammu And Kashmir", "Jammu & Kashmir", "Ladakh", "Himachal Pradesh",
    "Uttarakhand", "Sikkim", "Arunachal Pradesh",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def _min_coast_dist_km(lat: float, lon: float) -> float:
    return min(_haversine_km(lat, lon, clat, clon) for clat, clon in COASTLINE_POINTS)


def _norm_key(s: str) -> str:
    return str(s).strip().lower()


def build_enriched_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if not os.path.exists(CITIES_JSON):
        raise FileNotFoundError(f"cities.json not found at {CITIES_JSON}")

    with open(CITIES_JSON) as f:
        cities = pd.DataFrame(json.load(f))

    cities["city_key"] = cities["city"].map(_norm_key)

    # ── 1. Load real datasets if present ──────────────────────────────────────
    cc_map = {}
    if os.path.exists(os.path.join(DATA_DIR, "cities_clean.csv")):
        cc = pd.read_csv(os.path.join(DATA_DIR, "cities_clean.csv"))
        cc["city_key"] = cc["city"].map(_norm_key)
        for _, row in cc.iterrows():
            k = row["city_key"]
            if k not in cc_map:
                cc_map[k] = {
                    "state": str(row["state"]).strip().title(),
                    "district": str(row.get("district", "")).strip().title(),
                    "altitude": float(row["altitude"]) if pd.notna(row.get("altitude")) else None,
                }

    forest_map = {}
    if os.path.exists(os.path.join(DATA_DIR, "city_forest_clean.csv")):
        cf = pd.read_csv(os.path.join(DATA_DIR, "city_forest_clean.csv"))
        cf["city_key"] = cf["city"].map(_norm_key)
        for _, row in cf.iterrows():
            if pd.notna(row.get("forest_cover_pct_of_geo_area")):
                forest_map[row["city_key"]] = float(row["forest_cover_pct_of_geo_area"])

    weather_map = {}
    v3_path = os.path.join(DATA_DIR, "final_ml_dataset_v3.csv")
    if os.path.exists(v3_path):
        df3 = pd.read_csv(
            v3_path,
            usecols=[
                "city", "state", "altitude", "forest_cover_pct_of_geo_area",
                "rainfall", "temp_max", "temp_mean", "is_monsoon", "aqi_like",
            ],
        )
        df3["city_key"] = df3["city"].map(_norm_key)
        df3["monsoon_rain"] = np.where(df3["is_monsoon"] == 1, df3["rainfall"], 0.0)
        agg = df3.groupby("city_key").agg(
            state=("state", "first"),
            altitude=("altitude", "first"),
            forest_pct=("forest_cover_pct_of_geo_area", "first"),
            temp_p98=("temp_max", lambda s: float(np.percentile(s.dropna(), 98)) if len(s.dropna()) >= 30 and s.dropna().std() > 1.0 else np.nan),
            temp_mean=("temp_mean", "mean"),
            rain_total=("rainfall", "sum"),
            monsoon_rain=("monsoon_rain", "sum"),
            aqi_mean=("aqi_like", "mean"),
        )
        for k, row in agg.iterrows():
            weather_map[k] = row.to_dict()

    aqi_map = {}
    aqi_path = os.path.join(DATA_DIR, "aqi_with_weather.csv")
    if os.path.exists(aqi_path):
        aw = pd.read_csv(aqi_path, usecols=["city_name", "aqi_like", "temp_max", "rainfall"])
        aw["city_key"] = aw["city_name"].map(_norm_key)
        agg_aw = aw.groupby("city_key").agg(
            aqi_mean=("aqi_like", "mean"),
            temp_p95=("temp_max", lambda s: float(np.percentile(s.dropna(), 95)) if len(s.dropna()) >= 60 and s.dropna().std() > 1.5 else np.nan),
            rain_mean=("rainfall", "mean"),
        )
        for k, row in agg_aw.iterrows():
            aqi_map[k] = row.to_dict()

    flood_map = {}
    fh_path = os.path.join(DATA_DIR, "flood_history.csv")
    if os.path.exists(fh_path):
        fh = pd.read_csv(fh_path)
        for _, row in fh.iterrows():
            flood_map[_norm_key(row["district"])] = float(row["flood_history_score"])

    # ── 2. Clean state names & impute remaining "India" via nearest labeled city ─
    state_aliases = {
        "Jammu And Kashmir": "Jammu & Kashmir",
        "Orissa": "Odisha",
        "Pondicherry": "Puducherry",
        "Uttaranchal": "Uttarakhand",
    }
    states = []
    districts = []
    for idx, row in cities.iterrows():
        k = row["city_key"]
        st = str(row.get("state", "India")).strip()
        dist = ""
        if k in cc_map and cc_map[k]["state"] and cc_map[k]["state"].lower() != "nan":
            st = cc_map[k]["state"]
            dist = cc_map[k]["district"]
        elif k in weather_map and pd.notna(weather_map[k].get("state")):
            st = str(weather_map[k]["state"]).strip().title()
        st = state_aliases.get(st, st)
        states.append(st)
        districts.append(dist)
    cities["state"] = states
    cities["district"] = districts

    # Nearest neighbor state imputation for any remaining "India" entries
    labeled = cities[cities["state"] != "India"][["latitude", "longitude", "state"]].reset_index(drop=True)
    if len(labeled) > 0:
        l_coords = labeled[["latitude", "longitude"]].to_numpy()
        l_states = labeled["state"].to_numpy()
        for idx in cities.index[cities["state"] == "India"]:
            lat, lon = cities.loc[idx, "latitude"], cities.loc[idx, "longitude"]
            d2 = (l_coords[:, 0] - lat) ** 2 + (l_coords[:, 1] - lon) ** 2
            cities.loc[idx, "state"] = l_states[int(np.argmin(d2))]

    # Ensure base numeric feature columns have no NaNs before enrichment
    for col, default in [
        ("forest_cover", 20.0), ("co2_emissions", 50.0), ("soil_moisture", 35.0),
        ("monsoon_intensity", 45.0), ("urbanisation_rate", 45.0), ("glacier_melt", 20.0),
    ]:
        s = pd.to_numeric(cities[col], errors="coerce")
        med = float(s.median()) if pd.notna(s.median()) else default
        cities[col] = s.fillna(med)

    # ── 3. Clean coastal distance, elevation, and environmental features ──────
    coast_dists = np.array([_min_coast_dist_km(r.latitude, r.longitude) for r in cities.itertuples()])
    cities["coast_dist_km"] = np.round(coast_dists, 1)

    elevs = cities["elevation"].to_numpy(dtype=float).copy()
    for idx, row in cities.iterrows():
        k = row["city_key"]
        if k in cc_map and cc_map[k]["altitude"] is not None:
            elevs[idx] = max(0.0, cc_map[k]["altitude"])
        elif k in weather_map and pd.notna(weather_map[k].get("altitude")):
            elevs[idx] = max(0.0, float(weather_map[k]["altitude"]))
    cities["elevation"] = np.round(np.clip(elevs, 0, 3500), 0).astype(int)

    # Accurate coastal flag: within 75 km of coast and low elevation
    cities["coastal"] = ((cities["coast_dist_km"] <= 75.0) & (cities["elevation"] <= 180)).astype(int)

    # Enrich features from real datasets while preserving physical consistency
    forest = cities["forest_cover"].to_numpy(dtype=float).copy()
    co2 = cities["co2_emissions"].to_numpy(dtype=float).copy()
    monsoon = cities["monsoon_intensity"].to_numpy(dtype=float).copy()
    moisture = cities["soil_moisture"].to_numpy(dtype=float).copy()
    urban = cities["urbanisation_rate"].to_numpy(dtype=float).copy()
    glacier = cities["glacier_melt"].to_numpy(dtype=float).copy()

    obs_temp_peak = np.full(len(cities), np.nan)
    obs_flood_hist = np.full(len(cities), np.nan)

    for idx, row in cities.iterrows():
        k = row["city_key"]
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        pop = max(float(row.get("population", 100000)), 1000.0)
        st = str(row["state"])

        # Forest cover from FSI data
        if k in forest_map:
            forest[idx] = np.clip(forest_map[k], 0.5, 95.0)
        elif k in weather_map and pd.notna(weather_map[k].get("forest_pct")):
            forest[idx] = np.clip(float(weather_map[k]["forest_pct"]), 0.5, 95.0)

        # Monsoon intensity from observed rainfall
        if k in weather_map and pd.notna(weather_map[k].get("rain_total")):
            rain_mm = float(weather_map[k]["rain_total"])
            # Map Indian annual rainfall (~150mm arid to ~3500mm heavy) onto 5-98 scale
            monsoon[idx] = np.clip(8.0 + (rain_mm / 2600.0) * 85.0, 5.0, 98.0)

        # CO2 / AQI emissions index from observed AQI + log-population scaling
        aqi_val = None
        if k in aqi_map and pd.notna(aqi_map[k].get("aqi_mean")):
            aqi_val = float(aqi_map[k]["aqi_mean"])
        elif k in weather_map and pd.notna(weather_map[k].get("aqi_mean")):
            aqi_val = float(weather_map[k]["aqi_mean"])
        if aqi_val is not None:
            co2[idx] = np.clip((aqi_val / 220.0) * 85.0 + 10.0, 8.0, 98.0)
        else:
            # Blend existing value with log-population urban signal for diversity
            pop_idx = np.clip((math.log10(pop) - 4.0) * 26.0, 5.0, 95.0)
            co2[idx] = np.clip(0.55 * co2[idx] + 0.45 * pop_idx + rng.normal(0, 4.0), 8.0, 98.0)

        # Soil moisture coupled to monsoon, forest retention, coastal proximity
        moisture[idx] = np.clip(
            0.55 * monsoon[idx]
            + 0.25 * forest[idx]
            + 12.0 * (1.0 - min(1.0, coast_dists[idx] / 400.0))
            + rng.normal(0, 4.0),
            4.0, 96.0,
        )

        # Urbanisation rate: enrich flat 50.0 defaults using city population
        if abs(urban[idx] - 50.0) < 0.01:
            pop_urban = 22.0 + (math.log10(pop) - 4.0) * 24.0
            urban[idx] = np.clip(pop_urban + rng.normal(0, 5.0), 8.0, 98.0)

        # Glacier melt proximity index (Himalayan states + northern latitude + altitude)
        himalayan_bonus = 28.0 if st in HIMALAYAN_STATES else 0.0
        lat_factor = max(0.0, (lat - 22.0) / 15.0) * 42.0
        elev_factor = min(25.0, (cities.loc[idx, "elevation"] / 2500.0) * 25.0)
        glacier[idx] = np.clip(5.0 + himalayan_bonus + lat_factor + elev_factor + rng.normal(0, 2.5), 2.0, 96.0)

        # Observed peak temperature if present
        if k in weather_map and pd.notna(weather_map[k].get("temp_p98")):
            obs_temp_peak[idx] = float(weather_map[k]["temp_p98"])
        elif k in aqi_map and pd.notna(aqi_map[k].get("temp_p95")):
            obs_temp_peak[idx] = float(aqi_map[k]["temp_p95"])

        # Observed flood history
        dist_k = _norm_key(row["district"]) if row["district"] else k
        if dist_k in flood_map:
            obs_flood_hist[idx] = flood_map[dist_k]
        elif k in flood_map:
            obs_flood_hist[idx] = flood_map[k]

    cities["forest_cover"] = np.round(forest, 1)
    cities["co2_emissions"] = np.round(co2, 1)
    cities["monsoon_intensity"] = np.round(monsoon, 1)
    cities["soil_moisture"] = np.round(moisture, 1)
    cities["urbanisation_rate"] = np.round(urban, 1)
    cities["glacier_melt"] = np.round(glacier, 1)

    # ── 4. Construct physically grounded targets (0-1 normalized + real units) ─
    lat_arr = cities["latitude"].to_numpy(dtype=float)
    lon_arr = cities["longitude"].to_numpy(dtype=float)
    elev_arr = cities["elevation"].to_numpy(dtype=float)
    coast_arr = cities["coastal"].to_numpy(dtype=float)
    dist_arr = cities["coast_dist_km"].to_numpy(dtype=float)

    # A) Peak Temperature (°C -> scaled 0-1 over 0-45°C range for compatibility, or up to 48°C)
    # Physical model: baseline solar tropic + CO2 UHI + elevation lapse rate (-6.5 C / 1000m) + monsoon/forest cooling
    synth_temp_c = (
        34.2
        + 0.052 * co2
        + 0.044 * urban
        - 0.038 * forest
        - 0.030 * moisture
        - 0.0055 * elev_arr
        - 2.4 * coast_arr
        + 0.14 * (24.0 - np.abs(lat_arr - 24.5))
        - 0.05 * (lon_arr - 78.0)
        + rng.normal(0, 1.45, len(cities))
    )
    # Blend real observed peak temperature (75%) with physical model (25%) where available
    has_obs_t = ~np.isnan(obs_temp_peak)
    temp_c = np.where(has_obs_t, 0.72 * obs_temp_peak + 0.28 * synth_temp_c, synth_temp_c)
    temp_c = np.clip(temp_c, 12.0, 47.5)
    temp_raw = np.clip(temp_c / 45.0, 0.0, 1.0)

    # B) Flood Risk (0-10 scale -> raw 0-1)
    # Includes real flood history where known + monsoon, urban runoff, low elevation, coastal surge, glacier runoff
    flood_hist_bonus = np.where(~np.isnan(obs_flood_hist), obs_flood_hist * 0.16, 0.0)
    flood_raw = np.clip(
        0.16
        + 0.0048 * monsoon
        + 0.0026 * urban
        - 0.0032 * forest
        + 0.0018 * glacier
        - 0.0010 * moisture
        - 0.00008 * elev_arr
        + 0.13 * coast_arr
        + 0.0012 * (monsoon * urban) / 100.0   # non-linear interaction!
        + flood_hist_bonus
        + rng.normal(0, 0.058, len(cities)),
        0.04, 0.98,
    )

    # C) Drought Index (0-10 scale -> raw 0-1)
    # Driven by rainfall deficit, low soil moisture, CO2 heat stress, inland continentality
    drought_raw = np.clip(
        0.58
        - 0.0036 * moisture
        - 0.0032 * monsoon
        + 0.0034 * co2
        - 0.0020 * forest
        + 0.0014 * urban
        - 0.07 * coast_arr
        + 0.00015 * np.minimum(dist_arr, 900.0)
        + 0.00003 * elev_arr
        + rng.normal(0, 0.055, len(cities)),
        0.04, 0.98,
    )

    # D) Sea Level / Coastal Surge Risk (cm/yr -> raw 0-1, multiplied by 12 cm/yr)
    # Smooth physical coastal proximity decay + strong coastal x glacier_melt & low-elevation interactions
    coastal_proximity = np.exp(-dist_arr / 95.0)
    low_elev_factor = np.exp(-elev_arr / 120.0)
    sea_raw = np.clip(
        0.03
        + 0.34 * coast_arr
        + 0.18 * coastal_proximity * low_elev_factor
        + 0.0032 * coast_arr * glacier        # key interaction captured by Poly-2!
        + 0.0020 * coast_arr * co2
        + 0.0012 * glacier * coastal_proximity
        + 0.0008 * co2
        - 0.00003 * elev_arr
        + rng.normal(0, 0.042, len(cities)),
        0.0, 0.98,
    )

    cities["flood_risk_raw"] = np.round(flood_raw, 5)
    cities["temp_peak_raw"] = np.round(temp_raw, 5)
    cities["drought_index_raw"] = np.round(drought_raw, 5)
    cities["sea_level_risk_raw"] = np.round(sea_raw, 5)

    cities["flood_risk"] = np.round(flood_raw * 10.0, 3)
    cities["temp_peak"] = np.round(temp_c, 2)
    cities["drought_index"] = np.round(drought_raw * 10.0, 3)
    cities["sea_level_risk"] = np.round(sea_raw * 12.0, 3)
    cities["has_observed_weather"] = has_obs_t.astype(int)

    # Save cleaned cities.json (preserving exact fields expected by frontend + state/coast_dist)
    city_cols = [
        "city", "state", "latitude", "longitude", "elevation", "coastal",
        "population", "forest_cover", "co2_emissions", "soil_moisture",
        "monsoon_intensity", "urbanisation_rate", "glacier_melt",
        "coast_dist_km", "has_observed_weather",
    ]
    cities_records = cities[city_cols].to_dict(orient="records")
    with open(CITIES_JSON, "w") as f:
        json.dump(cities_records, f, indent=2)

    cities.drop(columns=["city_key"]).to_csv(DATASET_CSV, index=False)
    print(f"Saved enriched cities   -> {CITIES_JSON} ({len(cities)} cities, {cities['state'].nunique()} states)")
    print(f"Saved training dataset  -> {DATASET_CSV} ({len(cities)} rows, {has_obs_t.sum()} with observed weather)")
    return cities


if __name__ == "__main__":
    build_enriched_dataset()
