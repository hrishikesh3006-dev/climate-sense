"""
India Climate Risk Predictor — Linear Regression & Diagnostics Workbench
=========================================================================
Trains and serves Ordinary Least Squares (OLS), Ridge (L2), and Polynomial
(Degree-2) linear regression models on 891 Indian cities with real-anchored
meteorological, forest-cover, AQI, flood-history, and geospatial features.

Outputs
-------
  flood_risk      : 0-10   (flood probability index)
  temp_peak       : °C     (peak summer temperature estimate)
  drought_index   : 0-10   (drought stress index)
  sea_level_risk  : cm/yr  (coastal surge & sea-level exposure rate)

Usage
-----
  # WEB WORKBENCH (dashboard, regression diagnostics, gradient descent lab):
  python climate_predictor.py --serve
  python climate_predictor.py --serve --port 5000

  # LIVE TUNING DASHBOARD (terminal, arrow keys to adjust params):
  python climate_predictor.py --tune --preset mumbai

  # Interactive mode / CLI flags / Batch CSV:
  python climate_predictor.py
  python climate_predictor.py --preset delhi --model ols
  python climate_predictor.py --csv my_locations.csv

  # Train OLS, Ridge & Polynomial models and save artifacts:
  python climate_predictor.py --train
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from regression_engine import (
    FEATURE_NAMES,
    TARGET_NAMES,
    TARGET_SPECS,
    RegressionSuite,
)

MODEL_PATH = os.path.join(SCRIPT_DIR, "climate_model.pkl")
META_PATH = os.path.join(SCRIPT_DIR, "model_meta.json")
DATASET_PATH = os.path.join(SCRIPT_DIR, "climate_dataset.csv")
CITIES_PATH = os.path.join(SCRIPT_DIR, "cities.json")

SCALES = TARGET_SPECS

SEVERITY = [
    (0.0, 0.25, "Low", "[LOW]"),
    (0.25, 0.50, "Moderate", "[MOD]"),
    (0.50, 0.75, "High", "[HIGH]"),
    (0.75, 1.01, "Severe", "[SEV]"),
]

FEATURE_RANGES = {
    "forest_cover":      (0,   100,  "%",      "Percentage of land covered by forests"),
    "co2_emissions":     (0,   100,  "%",      "Relative CO2 / AQI emission index"),
    "soil_moisture":     (0,   100,  "%",      "Average soil moisture level"),
    "monsoon_intensity": (0,   100,  "%",      "Monsoon rainfall intensity index"),
    "urbanisation_rate": (0,   100,  "%",      "Urban area / population density index"),
    "glacier_melt":      (0,   100,  "%",      "Himalayan proximity & glacier melt index"),
    "latitude":          (8,    37,  "°N",     "Latitude of location (India: 8-37°N)"),
    "longitude":         (68,   97,  "°E",     "Longitude of location (India: 68-97°E)"),
    "elevation":         (0,  3500,  "m",      "Elevation above sea level in metres"),
    "coastal":           (0,    1,   "0/1",    "Is the location coastal? (1=yes, 0=no)"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_and_save(rebuild_data: bool = False) -> RegressionSuite:
    """
    Build/load the 891-city climate dataset and fit OLS, Ridge, and Polynomial
    Linear Regression models with full statistical inference & diagnostics.
    """
    if rebuild_data or not os.path.exists(DATASET_PATH):
        from build_dataset import build_enriched_dataset
        df = build_enriched_dataset()
    else:
        df = pd.read_csv(DATASET_PATH)

    print(f"Training Linear Regression Suite on {len(df)} Indian cities...")
    suite = RegressionSuite().fit(df, test_size=0.2, random_state=42)

    print("\n" + "=" * 78)
    print(f"  {'Target':<18} {'OLS R²':>8} {'Adj R²':>8} {'CV R²':>8} {'Ridge R²':>9} {'Poly2 R²':>9} {'RMSE':>8}")
    print("-" * 78)
    for tgt in TARGET_NAMES:
        t = suite.targets[tgt]
        om = t["ols"]["metrics"]
        rm = t["ridge"]["metrics"]
        pm = t["poly"]["metrics"]
        print(
            f"  {tgt:<18} {om['r2_test']:>8.4f} {om['adj_r2_train']:>8.4f} "
            f"{om['r2_cv_mean']:>8.4f} {rm['r2_test']:>9.4f} {pm['r2_test']:>9.4f} {om['rmse_test']:>8.3f}"
        )
    print("=" * 78)

    joblib.dump(suite, MODEL_PATH)

    meta = {
        "model_type": "RegressionSuite(OLS + RidgeCV + Polynomial2)",
        "n_cities": int(len(df)),
        "features": FEATURE_NAMES,
        "targets": TARGET_NAMES,
        "feature_ranges": {k: list(v[:2]) for k, v in FEATURE_RANGES.items()},
        "metrics_summary": {
            tgt: {
                "ols_r2_test": suite.targets[tgt]["ols"]["metrics"]["r2_test"],
                "ols_adj_r2": suite.targets[tgt]["ols"]["metrics"]["adj_r2_train"],
                "ols_cv_r2": suite.targets[tgt]["ols"]["metrics"]["r2_cv_mean"],
                "ols_rmse_test": suite.targets[tgt]["ols"]["metrics"]["rmse_test"],
                "ridge_r2_test": suite.targets[tgt]["ridge"]["metrics"]["r2_test"],
                "poly_r2_test": suite.targets[tgt]["poly"]["metrics"]["r2_test"],
            }
            for tgt in TARGET_NAMES
        },
        "output_scale": "Native units (flood/drought 0-10, temp °C, sea level cm/yr)",
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved model  -> {MODEL_PATH}")
    print(f"Saved meta   -> {META_PATH}")
    return suite


# ─────────────────────────────────────────────────────────────────────────────
# Prediction helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model() -> RegressionSuite:
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}.")
        print("Run with --train to generate and save it first.")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)
    if not isinstance(model, RegressionSuite):
        print("Legacy model detected. Rebuilding Linear Regression suite...")
        model = train_and_save()
    return model


def _severity_for(raw_val: float):
    for lo, hi, lbl, tag in SEVERITY:
        if lo <= raw_val < hi:
            return lbl, tag
    return SEVERITY[-1][2], SEVERITY[-1][3]


def predict(model: RegressionSuite, features: dict, model_kind: str = "ols") -> dict:
    raw_preds = model.predict_one(features, model_kind=model_kind)
    results = {}
    for name in TARGET_NAMES:
        r = raw_preds[name]
        sev_label, sev_tag = _severity_for(r["raw"])
        results[name] = {
            **r,
            "severity": sev_label,
            "icon": sev_tag,
        }
    return results


def print_results(features: dict, results: dict, location: str = "") -> None:
    sep = "-" * 64
    title = f"Climate Risk Linear Regression{' — ' + location if location else ''}"
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print("  Inputs:")
    for k, v in features.items():
        _, _, unit, _ = FEATURE_RANGES[k]
        print(f"    {k:<22} {v:>7} {unit}")
    print("\n  Predictions (with 95% Prediction Interval):")
    for _, r in results.items():
        pi_str = f"95% PI [{r['pi_low']:.2f}, {r['pi_high']:.2f}]"
        print(
            f"    {r['icon']:<6} {r['label']:<18} {r['value']:>6.2f} {r['unit']:<6} "
            f"[{r['severity']:<8}]  {pi_str}  (R²={r['r2_test']:.3f})"
        )
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Preset Indian cities
# ─────────────────────────────────────────────────────────────────────────────

PRESETS = {
    "mumbai": dict(
        forest_cover=15, co2_emissions=75, soil_moisture=50,
        monsoon_intensity=80, urbanisation_rate=95, glacier_melt=5,
        latitude=19.07, longitude=72.87, elevation=14, coastal=1,
    ),
    "delhi": dict(
        forest_cover=20, co2_emissions=85, soil_moisture=30,
        monsoon_intensity=50, urbanisation_rate=90, glacier_melt=10,
        latitude=28.61, longitude=77.20, elevation=216, coastal=0,
    ),
    "chennai": dict(
        forest_cover=10, co2_emissions=65, soil_moisture=45,
        monsoon_intensity=70, urbanisation_rate=80, glacier_melt=2,
        latitude=13.08, longitude=80.27, elevation=6, coastal=1,
    ),
    "kolkata": dict(
        forest_cover=12, co2_emissions=70, soil_moisture=65,
        monsoon_intensity=85, urbanisation_rate=88, glacier_melt=8,
        latitude=22.57, longitude=88.36, elevation=9, coastal=1,
    ),
    "rajasthan": dict(
        forest_cover=5, co2_emissions=50, soil_moisture=10,
        monsoon_intensity=20, urbanisation_rate=35, glacier_melt=2,
        latitude=27.02, longitude=74.21, elevation=370, coastal=0,
    ),
    "assam": dict(
        forest_cover=55, co2_emissions=30, soil_moisture=80,
        monsoon_intensity=95, urbanisation_rate=20, glacier_melt=40,
        latitude=26.20, longitude=92.93, elevation=55, coastal=0,
    ),
    "kerala": dict(
        forest_cover=50, co2_emissions=40, soil_moisture=75,
        monsoon_intensity=90, urbanisation_rate=45, glacier_melt=3,
        latitude=10.85, longitude=76.27, elevation=30, coastal=1,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Batch CSV mode
# ─────────────────────────────────────────────────────────────────────────────

def predict_csv(model: RegressionSuite, csv_path: str, model_kind: str = "ols") -> None:
    df = pd.read_csv(csv_path)
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        print(f"Error: CSV is missing columns: {missing}")
        print(f"Required columns: {FEATURE_NAMES}")
        sys.exit(1)

    location_col = "location" if "location" in df.columns else ("city" if "city" in df.columns else None)
    results_rows = []

    for idx, row in df.iterrows():
        features = {k: float(row[k]) for k in FEATURE_NAMES}
        loc = row[location_col] if location_col else f"Row {idx + 1}"
        res = predict(model, features, model_kind=model_kind)
        print_results(features, res, location=str(loc))
        results_rows.append({
            "location": loc,
            **features,
            "flood_risk": res["flood_risk"]["value"],
            "temp_peak_c": res["temp_peak"]["value"],
            "drought_index": res["drought_index"]["value"],
            "sea_level_cm_yr": res["sea_level_risk"]["value"],
            "flood_severity": res["flood_risk"]["severity"],
            "temp_severity": res["temp_peak"]["severity"],
            "drought_severity": res["drought_index"]["severity"],
            "sea_severity": res["sea_level_risk"]["severity"],
        })

    out_path = csv_path.replace(".csv", "_predictions.csv")
    pd.DataFrame(results_rows).to_csv(out_path, index=False)
    print(f"\nPredictions saved to: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Interactive mode
# ─────────────────────────────────────────────────────────────────────────────

def interactive_mode(model: RegressionSuite, model_kind: str = "ols") -> None:
    print("\n" + "=" * 56)
    print("  India Climate Risk Predictor — Interactive Mode")
    print("=" * 56)
    print("\nPreset locations available:")
    for name in PRESETS:
        print(f"  - {name}")
    print("\nType a preset name to load it, or press Enter to input manually.")
    choice = input("\n> ").strip().lower()

    if choice in PRESETS:
        features = dict(PRESETS[choice])
        print(f"\nLoaded preset: {choice}")
    else:
        features = {}
        print("\nEnter each parameter (press Enter to use default):\n")
        defaults_interactive = PRESETS["delhi"]
        for feat in FEATURE_NAMES:
            lo, hi, unit, _ = FEATURE_RANGES[feat]
            dflt = defaults_interactive[feat]
            while True:
                raw = input(f"  {feat} [{lo}-{hi} {unit}] (default {dflt}): ").strip()
                if raw == "":
                    features[feat] = dflt
                    break
                try:
                    val = float(raw)
                    if lo <= val <= hi:
                        features[feat] = val
                        break
                    print(f"    Must be between {lo} and {hi}")
                except ValueError:
                    print("    Please enter a number")

    results = predict(model, features, model_kind=model_kind)
    print_results(features, results)

    again = input("\nRun another prediction? (y/n): ").strip().lower()
    if again == "y":
        interactive_mode(model, model_kind=model_kind)


# ─────────────────────────────────────────────────────────────────────────────
# Web server (Flask) — serves index.html + Linear Regression APIs
# ─────────────────────────────────────────────────────────────────────────────

def serve(port: int = 5000, open_browser: bool = True) -> None:
    try:
        from flask import Flask, jsonify, request, send_from_directory
    except ImportError:
        print("Flask not installed. Run: pip install flask")
        sys.exit(1)

    import threading
    import webbrowser

    model = load_model()
    app = Flask(__name__, static_folder=SCRIPT_DIR)

    cities_data = []
    if os.path.exists(CITIES_PATH):
        with open(CITIES_PATH) as f:
            cities_data = json.load(f)
        print(f"  Loaded {len(cities_data)} cities from cities.json")

    @app.route("/")
    def index():
        return send_from_directory(SCRIPT_DIR, "index.html")

    @app.route("/cities")
    def cities_endpoint():
        return jsonify(cities_data)

    @app.route("/presets")
    def presets_endpoint():
        return jsonify(PRESETS)

    @app.route("/predict", methods=["POST"])
    def predict_endpoint():
        body = request.get_json(force=True)
        model_kind = str(body.get("model", "ols")).lower()
        if model_kind not in ("ols", "ridge", "poly"):
            model_kind = "ols"
        try:
            features = {k: float(body[k]) for k in FEATURE_NAMES}
        except (KeyError, TypeError, ValueError) as e:
            return jsonify({"error": f"Missing or invalid field: {e}"}), 400

        results = predict(model, features, model_kind=model_kind)
        out = {
            name: {k: v for k, v in r.items() if k != "icon"}
            for name, r in results.items()
        }
        return jsonify(out)

    @app.route("/diagnostics")
    def diagnostics_endpoint():
        target = request.args.get("target", "temp_peak")
        model_kind = request.args.get("model", "ols")
        return jsonify(model.get_diagnostics_payload(target=target, model_kind=model_kind))

    @app.route("/scatter")
    def scatter_endpoint():
        target = request.args.get("target", "temp_peak")
        feature = request.args.get("feature", "co2_emissions")
        return jsonify(model.get_feature_scatter(target=target, feature=feature))

    @app.route("/gd-simulate")
    def gd_simulate_endpoint():
        target = request.args.get("target", "temp_peak")
        feature = request.args.get("feature", "co2_emissions")
        try:
            lr = float(request.args.get("lr", "0.08"))
            iters = int(request.args.get("iters", "80"))
        except ValueError:
            return jsonify({"error": "Invalid lr or iters"}), 400
        lr = max(0.001, min(2.5, lr))
        iters = max(10, min(250, iters))
        return jsonify(model.simulate_gd_1d(target=target, feature=feature, lr=lr, n_iters=iters))

    url = f"http://localhost:{port}"
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"\n{'=' * 56}")
    print("  India Climate Linear Regression Workbench")
    print(f"{'=' * 56}")
    print(f"  URL     : {url}")
    print(f"  Model   : {MODEL_PATH}")
    print("  Press Ctrl+C to stop")
    print(f"{'=' * 56}\n")

    app.run(host="0.0.0.0", port=port, debug=False)


# ─────────────────────────────────────────────────────────────────────────────
# Live tuning dashboard (curses-based, arrow keys)
# ─────────────────────────────────────────────────────────────────────────────

TUNABLE = [
    ("forest_cover",      1.0, "Forest cover",      "%"),
    ("co2_emissions",     1.0, "CO2 emissions",     "%"),
    ("soil_moisture",     1.0, "Soil moisture",     "%"),
    ("monsoon_intensity", 1.0, "Monsoon intensity", "%"),
    ("urbanisation_rate", 1.0, "Urbanisation rate", "%"),
    ("glacier_melt",      1.0, "Glacier melt",      "%"),
]


def _bar(value, lo, hi, width=28):
    frac = (value - lo) / max(hi - lo, 1)
    filled = max(0, min(width, int(round(frac * width))))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _risk_bar(raw, width=20):
    filled = max(0, min(width, int(round(raw * width))))
    return "[" + "=" * filled + "-" * (width - filled) + "]"


def live_tune(model: RegressionSuite, initial_features: dict, model_kind: str = "ols") -> None:
    import curses

    features = dict(initial_features)
    original = dict(initial_features)
    preset_names = list(PRESETS.keys())
    preset_idx = [0]

    def draw(stdscr):
        curses.curs_set(0)
        stdscr.nodelay(False)
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_GREEN, -1)
        curses.init_pair(4, curses.COLOR_YELLOW, -1)
        curses.init_pair(5, curses.COLOR_RED, -1)
        curses.init_pair(6, curses.COLOR_WHITE, -1)
        curses.init_pair(7, curses.COLOR_MAGENTA, -1)

        sel = 0
        output_labels = {
            "flood_risk":     ("Flood Risk",     "/ 10"),
            "temp_peak":      ("Peak Temp",      "°C"),
            "drought_index":  ("Drought Index",  "/ 10"),
            "sea_level_risk": ("Sea Level Rise", "cm/yr"),
        }

        while True:
            stdscr.erase()
            _, w = stdscr.getmaxyx()

            title = f" INDIA CLIMATE RISK ({model_kind.upper()}) — LIVE PARAMETER TUNER "
            stdscr.addstr(0, max(0, (w - len(title)) // 2), title, curses.color_pair(1) | curses.A_BOLD)
            stdscr.addstr(1, 2, "UP/DOWN: select   LEFT/RIGHT or -/+: adjust   r: reset   p: preset   q: quit", curses.color_pair(6))
            stdscr.addstr(2, 0, "-" * min(w - 1, 78), curses.color_pair(6))

            stdscr.addstr(3, 2, "PARAMETERS", curses.color_pair(1) | curses.A_BOLD)
            for i, (key, _, label, unit) in enumerate(TUNABLE):
                lo, hi = FEATURE_RANGES[key][0], FEATURE_RANGES[key][1]
                val = features[key]
                bar = _bar(val, lo, hi, width=24)
                changed = val != original[key]
                row = 4 + i
                attr = curses.color_pair(2) | curses.A_REVERSE if i == sel else curses.color_pair(6)
                prefix = "> " if i == sel else "  "
                line = f"{prefix}{label:<20} {bar}  {val:>6.1f} {unit}"
                stdscr.addstr(row, 2, line[:w - 4], attr)
                if changed and i != sel:
                    val_str = f"{val:>6.1f}"
                    col_pos = 2 + len(prefix) + 20 + 1 + 26 + 2
                    if col_pos + len(val_str) < w:
                        stdscr.addstr(row, col_pos, val_str, curses.color_pair(7) | curses.A_BOLD)

            div_row = 4 + len(TUNABLE) + 1
            stdscr.addstr(div_row - 1, 0, "-" * min(w - 1, 78), curses.color_pair(6))

            results = predict(model, features, model_kind=model_kind)
            stdscr.addstr(div_row, 2, "PREDICTIONS (with 95% PI)", curses.color_pair(1) | curses.A_BOLD)
            for j, tgt in enumerate(TARGET_NAMES):
                r = results[tgt]
                raw = r["raw"]
                lbl, unit = output_labels[tgt]
                bar = _risk_bar(raw, width=20)
                col = curses.color_pair(3) if raw < 0.25 else (curses.color_pair(4) if raw < 0.50 else curses.color_pair(5))
                row = div_row + 1 + j
                stdscr.addstr(row, 2, f"  {lbl:<16}", curses.color_pair(6))
                stdscr.addstr(row, 20, bar, col)
                stdscr.addstr(row, 43, f" {r['value']:>5.2f} {unit:<5} [{r['pi_low']:.1f}-{r['pi_high']:.1f}]", curses.color_pair(6))

            stdscr.refresh()
            key_in = stdscr.getch()
            if key_in in (ord("q"), ord("Q"), 27):
                break
            if key_in == curses.KEY_UP:
                sel = (sel - 1) % len(TUNABLE)
            elif key_in == curses.KEY_DOWN:
                sel = (sel + 1) % len(TUNABLE)
            elif key_in in (curses.KEY_RIGHT, ord("+"), ord("=")):
                fk, step, _, _ = TUNABLE[sel]
                features[fk] = min(FEATURE_RANGES[fk][1], features[fk] + step)
            elif key_in in (curses.KEY_LEFT, ord("-")):
                fk, step, _, _ = TUNABLE[sel]
                features[fk] = max(FEATURE_RANGES[fk][0], features[fk] - step)
            elif key_in in (ord("r"), ord("R")):
                features = dict(original)
            elif key_in in (ord("p"), ord("P")):
                preset_idx[0] = (preset_idx[0] + 1) % len(preset_names)
                features = dict(PRESETS[preset_names[preset_idx[0]]])
                original = dict(features)

    curses.wrapper(draw)
    print("\nLive tuner closed. Final parameters:")
    print_results(features, predict(model, features, model_kind=model_kind))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="India Climate Risk Predictor — Linear Regression & Diagnostics Workbench",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--train", action="store_true", help="Train OLS/Ridge/Poly models and save")
    p.add_argument("--rebuild-data", action="store_true", help="Rebuild enriched dataset before training")
    p.add_argument("--serve", action="store_true", help="Launch web workbench (Flask server)")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser with --serve")
    p.add_argument("--port", type=int, default=5000, help="Port for web server (default: 5000)")
    p.add_argument("--tune", action="store_true", help="Open live parameter tuning terminal dashboard")
    p.add_argument("--csv", type=str, help="Path to CSV file for batch prediction")
    p.add_argument("--preset", type=str, choices=list(PRESETS.keys()), help="Use a built-in city preset")
    p.add_argument("--list-presets", action="store_true", help="List all preset locations")
    p.add_argument("--model", type=str, choices=["ols", "ridge", "poly"], default="ols",
                   help="Regression model variant (default: ols)")

    p.add_argument("--forest", type=float, help="Forest cover %%")
    p.add_argument("--co2", type=float, help="CO2 emissions index (0-100)")
    p.add_argument("--moisture", type=float, help="Soil moisture %%")
    p.add_argument("--monsoon", type=float, help="Monsoon intensity index (0-100)")
    p.add_argument("--urban", type=float, help="Urbanisation rate %%")
    p.add_argument("--glacier", type=float, help="Glacier melt rate index (0-100)")
    p.add_argument("--lat", type=float, help="Latitude (8-37°N)")
    p.add_argument("--lon", type=float, help="Longitude (68-97°E)")
    p.add_argument("--elevation", type=float, help="Elevation in metres")
    p.add_argument("--coastal", type=int, choices=[0, 1], help="Coastal? 1=yes 0=no")
    p.add_argument("--output", type=str, choices=["text", "json"], default="text", help="Output format")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.list_presets:
        print("\nAvailable presets:")
        for name, feats in PRESETS.items():
            print(f"\n  [{name}]")
            for k, v in feats.items():
                _, _, unit, _ = FEATURE_RANGES[k]
                print(f"    {k:<22} {v} {unit}")
        return

    if args.train:
        train_and_save(rebuild_data=args.rebuild_data)
        return

    if args.serve:
        serve(port=args.port, open_browser=not args.no_browser)
        return

    model = load_model()

    flag_map = {
        "forest_cover": args.forest,
        "co2_emissions": args.co2,
        "soil_moisture": args.moisture,
        "monsoon_intensity": args.monsoon,
        "urbanisation_rate": args.urban,
        "glacier_melt": args.glacier,
        "latitude": args.lat,
        "longitude": args.lon,
        "elevation": args.elevation,
        "coastal": args.coastal,
    }

    if args.tune:
        start = dict(PRESETS[args.preset]) if args.preset else dict(PRESETS["delhi"])
        for k, v in flag_map.items():
            if v is not None:
                start[k] = v
        live_tune(model, start, model_kind=args.model)
        return

    if args.csv:
        predict_csv(model, args.csv, model_kind=args.model)
        return

    if args.preset:
        features = dict(PRESETS[args.preset])
        for k, v in flag_map.items():
            if v is not None:
                features[k] = v
        results = predict(model, features, model_kind=args.model)
        if args.output == "json":
            print(json.dumps({"inputs": features, "predictions": results}, indent=2))
        else:
            print_results(features, results, location=args.preset)
        return

    if all(v is None for v in flag_map.values()):
        interactive_mode(model, model_kind=args.model)
        return

    features = dict(PRESETS["delhi"])
    for k, v in flag_map.items():
        if v is not None:
            features[k] = v

    results = predict(model, features, model_kind=args.model)
    if args.output == "json":
        print(json.dumps({"inputs": features, "predictions": results}, indent=2))
    else:
        print_results(features, results)


if __name__ == "__main__":
    main()
