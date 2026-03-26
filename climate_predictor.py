import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "climate_model.pkl")

SCALES = {
    "flood_risk": {"multiplier": 10, "unit": "/ 10"},
    "drought_index": {"multiplier": 10, "unit": "/ 10"},
    "sea_level_risk": {"multiplier": 12, "unit": "cm/yr"},
}

FEATURE_NAMES = [
    "forest_cover", "co2_emissions", "soil_moisture", "monsoon_intensity",
    "urbanisation_rate", "glacier_melt", "latitude", "longitude",
    "elevation", "coastal", "flood_history_score"
]


# ───────── TRAIN ─────────
def train_and_save():
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("india_climate_dataset.csv")

    X = df[FEATURE_NAMES]
    y = df[["flood_risk", "drought_index", "sea_level_risk"]]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("gbr", MultiOutputRegressor(GradientBoostingRegressor()))
    ])

    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)

    print("Model trained successfully")


# ───────── LOAD ─────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Run --train first")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


# ───────── PREDICT ─────────
def predict(model, features):
    row = np.array([[features[k] for k in FEATURE_NAMES]])
    raw = model.predict(row)[0]

    targets = ["flood_risk", "drought_index", "sea_level_risk"]

    out = {}
    for i, name in enumerate(targets):
        val = float(np.clip(raw[i], 0, 1))
        out[name] = {
            "value": round(val * SCALES[name]["multiplier"], 2),
            "unit": SCALES[name]["unit"]
        }

    return out


# ───────── SERVER ─────────
def serve():
    from flask import Flask, request, jsonify, send_from_directory
    import threading, webbrowser

    model = load_model()
    df = pd.read_csv("india_climate_dataset.csv")

    app = Flask(__name__, static_folder=SCRIPT_DIR)

    # ── INDEX ──
    @app.route("/")
    def index():
        return send_from_directory(SCRIPT_DIR, "index.html")

    # ── PREDICT ──
    @app.route("/predict", methods=["POST"])
    def predict_endpoint():
        body = request.get_json(force=True)

        # ensure all features exist
        features = {}
        for k in FEATURE_NAMES:
            features[k] = float(body.get(k, 0.1))

        city = request.args.get("name")
        temp_final = 30  # default fallback

        if city:
            rows = df[df["district"] == city]

            if not rows.empty:
                row = rows.iloc[0]

                # flood history
                if "flood_history_score" in row:
                    features["flood_history_score"] = float(row["flood_history_score"])

                # base temp from dataset
                base_temp = float(row.get("temp_peak", 30))

                # adjustments
                temp_adjust = (
                    0.03 * features["co2_emissions"]
                    - 0.02 * features["forest_cover"]
                    - 0.001 * features["elevation"]
                    + 0.01 * features["urbanisation_rate"]
                )

                temp_final = base_temp + temp_adjust

        results = predict(model, features)

        results["temp_peak"] = {
            "value": round(temp_final, 2),
            "unit": "°C"
        }

        return jsonify(results)

    # ── CITIES ──
    @app.route("/cities")
    def cities():
        return jsonify(sorted(df["district"].unique().tolist()))

    # ── CITY DATA ──
    @app.route("/city-data")
    def city_data():
        name = request.args.get("name")

        rows = df[df["district"] == name]

        if rows.empty:
            return jsonify({"error": "City not found"}), 404

        row = rows.iloc[0]

        return jsonify({
            "forest": float(row["forest_cover"]),
            "co2": float(row["co2_emissions"]),
            "moisture": float(row["soil_moisture"]),
            "monsoon": float(row["monsoon_intensity"]),
            "urban": float(row["urbanisation_rate"]),
            "glacier": float(row["glacier_melt"]),
            "lat": float(row["latitude"]),
            "lon": float(row["longitude"]),
            "elevation": float(row["elevation"]),
            "coastal": int(row["coastal"])
        })

    # ── AUTO OPEN ──
    threading.Timer(1.2, lambda: webbrowser.open("http://localhost:5000")).start()

    print("\nServer running at http://localhost:5000\n")

    app.run()


# ───────── MAIN ─────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()

    if args.train:
        train_and_save()
    elif args.serve:
        serve()
    else:
        print("Use --train or --serve")


if __name__ == "__main__":
    main()
