import pandas as pd
import os

DATA_DIR = "/home/hrishi/datasets"
OUTPUT_FILE = "india_climate_dataset.csv"

print("Loading datasets...")

rain = pd.read_csv(os.path.join(DATA_DIR, "rainfall.csv"), sep=";")
aqi = pd.read_csv(os.path.join(DATA_DIR, "aqi.csv"))
forest = pd.read_excel(os.path.join(DATA_DIR, "forest_coverage.xlsx"))
census = pd.read_csv(os.path.join(DATA_DIR, "census.csv"))

# ✅ FIXED GEO
geo = pd.read_csv(
    os.path.join(DATA_DIR, "geolocations-indian-cities.csv"),
    encoding="latin1"
)

# ✅ THESE ARE ALREADY PROCESSED FILES
floods = pd.read_csv(os.path.join(DATA_DIR, "flood_history.csv"))
climate = pd.read_csv(os.path.join(DATA_DIR, "temperature.csv"))

# ─────────────────────────────────────────────
# CLEAN COLUMN NAMES
# ─────────────────────────────────────────────

for df in [rain, aqi, forest, census]:
    df.columns = df.columns.str.replace('"', '').str.strip().str.lower()

# ─────────────────────────────────────────────
# CLEAN GEO
# ─────────────────────────────────────────────

geo.columns = geo.columns.str.lower().str.strip()

geo = geo.rename(columns={
    "name": "district",
    "latitude": "latitude",
    "longitude": "longitude",
    "digital elevation model": "elevation"
})

geo["district"] = geo["district"].str.strip().str.title()
geo["elevation"] = pd.to_numeric(geo["elevation"], errors="coerce")

# ─────────────────────────────────────────────
# CLEAN CLIMATE
# ─────────────────────────────────────────────

climate.columns = climate.columns.str.lower().str.strip()
climate["district"] = climate["district"].str.strip().str.title()

# ─────────────────────────────────────────────
# CLEAN FLOODS
# ─────────────────────────────────────────────

floods.columns = floods.columns.str.lower().str.strip()
floods["district"] = floods["district"].str.strip().str.title()

# ─────────────────────────────────────────────
# FIX RAINFALL
# ─────────────────────────────────────────────

print("Fixing rainfall...")

rain["rainfall"] = rain.iloc[:, 3:].apply(pd.to_numeric, errors="coerce").sum(axis=1)

rain = rain.rename(columns={
    "district": "district",
    "state": "state"
})

rain = rain[["district", "state", "rainfall"]]

# ─────────────────────────────────────────────
# FIX AQI
# ─────────────────────────────────────────────

aqi = aqi.rename(columns={
    "district": "district",
    "state": "state",
    "current aqi": "aqi"
})

aqi["aqi"] = pd.to_numeric(aqi["aqi"], errors="coerce")
aqi = aqi[["district", "state", "aqi"]]

# ─────────────────────────────────────────────
# FIX CENSUS
# ─────────────────────────────────────────────

census = census.rename(columns={
    "district name": "district",
    "state name": "state"
})

census["urbanisation_rate"] = pd.to_numeric(
    census["literate"], errors="coerce"
) / pd.to_numeric(
    census["population"], errors="coerce"
) * 100

census = census[["district", "state", "urbanisation_rate"]]

# ─────────────────────────────────────────────
# FIX FOREST
# ─────────────────────────────────────────────

forest = forest.rename(columns={
    "state/uts": "state"
})

forest["forest_cover"] = pd.to_numeric(forest.iloc[:, -1], errors="coerce")
forest["forest_cover"] = forest["forest_cover"].fillna(forest["forest_cover"].mean())

forest = forest[["state", "forest_cover"]]

# ─────────────────────────────────────────────
# CLEAN TEXT
# ─────────────────────────────────────────────

def clean_text(df):
    df["district"] = df["district"].astype(str).str.strip().str.title()
    df["state"] = df["state"].astype(str).str.strip().str.title()
    return df

rain = clean_text(rain)
aqi = clean_text(aqi)
census = clean_text(census)
forest["state"] = forest["state"].astype(str).str.strip().str.title()

# ─────────────────────────────────────────────
# MERGE
# ─────────────────────────────────────────────

print("Merging...")

df = rain.merge(aqi, on=["district", "state"], how="inner")
df = df.merge(census, on=["district", "state"], how="inner")
df = df.merge(forest, on="state", how="left")

# ─────────────────────────────────────────────
# GEO MERGE
# ─────────────────────────────────────────────

df = df.merge(geo, on="district", how="left")

df["latitude"] = df["latitude"].fillna(20)
df["longitude"] = df["longitude"].fillna(78)
df["elevation"] = df["elevation"].fillna(df["elevation"].mean())

# ─────────────────────────────────────────────
# ADD FLOOD HISTORY (FIXED)
# ─────────────────────────────────────────────

df = df.merge(floods, on="district", how="left")
df["flood_history_score"] = df["flood_history_score"].fillna(0.1)

# ─────────────────────────────────────────────
# FEATURES
# ─────────────────────────────────────────────

print("Creating features...")

df["monsoon_intensity"] = df["rainfall"]
df["soil_moisture"] = df["rainfall"] * 0.6
df["co2_emissions"] = df["aqi"]

df["glacier_melt"] = df["state"].apply(
    lambda x: 60 if x in ["Himachal Pradesh", "Uttarakhand", "Jammu And Kashmir"] else 10
)

coastal_states = ["Maharashtra", "Tamil Nadu", "Kerala", "Gujarat", "West Bengal", "Goa"]
df["coastal"] = df["state"].isin(coastal_states).astype(int)

# ─────────────────────────────────────────────
# TARGETS
# ─────────────────────────────────────────────

print("Creating targets...")

df["flood_risk"] = (
    0.4 * df["monsoon_intensity"] +
    30 * df["coastal"] +
    0.2 * df["urbanisation_rate"] +
    50 * df["flood_history_score"]
)

df["drought_index"] = (
    100 - df["soil_moisture"] +
    0.2 * df["co2_emissions"]
)

df["sea_level_risk"] = df["coastal"] * (
    0.5 * df["glacier_melt"] +
    0.3 * df["co2_emissions"]
)

# ─────────────────────────────────────────────
# ADD TEMPERATURE
# ─────────────────────────────────────────────

df = df.merge(climate, on="district", how="left")

df["temp_peak"] = pd.to_numeric(df["temp_peak"], errors="coerce")
df["temp_peak"] = df["temp_peak"].fillna(df["temp_peak"].mean())

# ─────────────────────────────────────────────
# NORMALIZE
# ─────────────────────────────────────────────

print("Normalizing...")

for col in ["monsoon_intensity", "co2_emissions", "soil_moisture"]:
    df[col] = df[col] / df[col].max() * 100

num_cols = df.select_dtypes(include=["number"]).columns
df[num_cols] = df[num_cols].clip(lower=0)

# ─────────────────────────────────────────────
# FINAL
# ─────────────────────────────────────────────

df = df.dropna()

final_columns = [
    "district",
    "forest_cover",
    "co2_emissions",
    "soil_moisture",
    "monsoon_intensity",
    "urbanisation_rate",
    "glacier_melt",
    "latitude",
    "longitude",
    "elevation",
    "coastal",
    "flood_history_score",
    "flood_risk",
    "temp_peak",
    "drought_index",
    "sea_level_risk"
]

df = df[final_columns]

df.to_csv(OUTPUT_FILE, index=False)

print(f"\n✅ Dataset created: {OUTPUT_FILE}")
print(f"Rows: {len(df)}")
