"""
Mathematical Linear Regression Engine for India Climate Risk Workbench.

Implements:
  - Closed-form Ordinary Least Squares (OLS) with exact frequentist inference:
    * Raw & standardized coefficients (beta, beta*)
    * Standard errors, t-statistics, two-sided p-values, 95% confidence intervals
    * Variance Inflation Factors (VIF) for multicollinearity
    * ANOVA variance decomposition: SST = SSR + SSE, R², Adjusted R², F-stat
    * Hat matrix leverage h_ii, studentized residuals, Cook's distance, Normal Q-Q
    * Exact 95% Confidence Intervals & Prediction Intervals for new observations
    * Exact linear feature attribution relative to national mean
  - Ridge (L2) Regression with cross-validated alpha
  - Polynomial (Degree 2) Linear Regression with Ridge regularization
  - Batch Gradient Descent solver for interactive convergence visualization
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

FEATURE_NAMES = [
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
]

FEATURE_LABELS = {
    "forest_cover": "Forest Cover (%)",
    "co2_emissions": "CO₂ / AQI Index",
    "soil_moisture": "Soil Moisture (%)",
    "monsoon_intensity": "Monsoon Intensity",
    "urbanisation_rate": "Urbanisation Rate (%)",
    "glacier_melt": "Glacier Melt Index",
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "elevation": "Elevation (m)",
    "coastal": "Coastal (0/1)",
}

TARGET_SPECS = {
    "flood_risk": {"multiplier": 10.0, "unit": "/ 10", "label": "Flood Risk"},
    "temp_peak": {"multiplier": 45.0, "unit": "°C", "label": "Peak Temperature"},
    "drought_index": {"multiplier": 10.0, "unit": "/ 10", "label": "Drought Index"},
    "sea_level_risk": {"multiplier": 12.0, "unit": "cm/yr", "label": "Sea Level Rise"},
}

TARGET_NAMES = list(TARGET_SPECS.keys())


def _significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "."
    return ""


def _compute_vifs(X: np.ndarray) -> List[float]:
    """Compute Variance Inflation Factor for each feature column in X."""
    n, p = X.shape
    vifs = []
    for j in range(p):
        y_j = X[:, j]
        X_other = np.delete(X, j, axis=1)
        X_des = np.column_stack([np.ones(n), X_other])
        beta, *_ = np.linalg.lstsq(X_des, y_j, rcond=None)
        y_hat = X_des @ beta
        sst = float(np.sum((y_j - np.mean(y_j)) ** 2))
        sse = float(np.sum((y_j - y_hat) ** 2))
        r2_j = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        r2_j = min(r2_j, 0.9999)
        vifs.append(round(1.0 / (1.0 - r2_j), 3))
    return vifs


def _variance_stats(y_true: np.ndarray, y_pred: np.ndarray, p: int) -> Dict[str, float]:
    n = len(y_true)
    y_mean = float(np.mean(y_true))
    resid = y_true - y_pred
    sst = float(np.sum((y_true - y_mean) ** 2))
    sse = float(np.sum(resid ** 2))
    ssr = float(np.sum((y_pred - y_mean) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, (n - p - 1))
    rmse = float(np.sqrt(sse / max(1, n)))
    mae = float(np.mean(np.abs(resid)))
    rse = float(np.sqrt(sse / max(1, n - p - 1)))
    return {
        "sst": round(sst, 4),
        "ssr": round(ssr, 4),
        "sse": round(sse, 4),
        "var_total": round(sst / max(1, n - 1), 4),
        "var_explained": round(ssr / max(1, n - 1), 4),
        "var_unexplained": round(sse / max(1, n - 1), 4),
        "r2": round(r2, 5),
        "adj_r2": round(adj_r2, 5),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "rse": round(rse, 4),
    }


def run_gradient_descent(
    X_std_tr: np.ndarray,
    y_tr: np.ndarray,
    X_std_te: np.ndarray,
    y_te: np.ndarray,
    lr: float = 0.08,
    n_iters: int = 120,
) -> Dict[str, Any]:
    """
    Run Batch Gradient Descent on standardized features and unstandardized target
    to trace MSE, R², and standardized coefficient trajectories step-by-step.
    """
    n_tr, p = X_std_tr.shape
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) or 1.0

    # Optimize in standardized y space so lr behaves consistently across targets,
    # then rescale MSE and coefficients back to real target units.
    y_tr_z = (y_tr - y_mean) / y_std
    w = np.zeros(p, dtype=float)
    b = 0.0

    sst_tr = float(np.sum((y_tr - y_mean) ** 2))
    sst_te = float(np.sum((y_te - np.mean(y_te)) ** 2))

    # Exact OLS reference in standardized space
    X_aug = np.column_stack([np.ones(n_tr), X_std_tr])
    ols_theta, *_ = np.linalg.lstsq(X_aug, y_tr_z, rcond=None)
    ols_w = ols_theta[1:]
    ols_pred_tr = (ols_theta[0] + X_std_tr @ ols_w) * y_std + y_mean
    ols_mse_tr = float(np.mean((y_tr - ols_pred_tr) ** 2))
    ols_r2_tr = float(1.0 - np.sum((y_tr - ols_pred_tr) ** 2) / sst_tr) if sst_tr > 1e-12 else 0.0

    iters: List[int] = []
    mse_tr_hist: List[float] = []
    mse_te_hist: List[float] = []
    r2_tr_hist: List[float] = []
    r2_te_hist: List[float] = []
    weights_hist: List[List[float]] = []

    diverged = False
    for it in range(n_iters + 1):
        pred_tr_z = b + X_std_tr @ w
        pred_tr = pred_tr_z * y_std + y_mean
        pred_te = (b + X_std_te @ w) * y_std + y_mean

        if not np.all(np.isfinite(pred_tr)) or np.max(np.abs(pred_tr)) > 1e6:
            diverged = True
            break

        sse_tr = float(np.sum((y_tr - pred_tr) ** 2))
        sse_te = float(np.sum((y_te - pred_te) ** 2))
        if it > 0 and sse_tr > 12.0 * max(1e-6, sst_tr):
            diverged = True
            break
        mse_tr = sse_tr / n_tr
        mse_te = sse_te / len(y_te)
        r2_tr = 1.0 - sse_tr / sst_tr if sst_tr > 1e-12 else 0.0
        r2_te = 1.0 - sse_te / sst_te if sst_te > 1e-12 else 0.0

        iters.append(it)
        mse_tr_hist.append(round(mse_tr, 5))
        mse_te_hist.append(round(mse_te, 5))
        r2_tr_hist.append(round(r2_tr, 5))
        r2_te_hist.append(round(r2_te, 5))
        weights_hist.append([round(float(v), 5) for v in w])

        if it < n_iters:
            err_z = pred_tr_z - y_tr_z
            grad_w = (X_std_tr.T @ err_z) / n_tr
            grad_b = float(np.mean(err_z))
            w = w - lr * grad_w
            b = b - lr * grad_b

    return {
        "lr": lr,
        "n_iters": len(iters) - 1,
        "diverged": diverged,
        "iterations": iters,
        "mse_train": mse_tr_hist,
        "mse_test": mse_te_hist,
        "r2_train": r2_tr_hist,
        "r2_test": r2_te_hist,
        "weights_history": weights_hist,
        "ols_weights": [round(float(v), 5) for v in ols_w],
        "ols_mse_train": round(ols_mse_tr, 5),
        "ols_r2_train": round(ols_r2_tr, 5),
    }


def simulate_1d_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    lr: float = 0.08,
    n_iters: int = 80,
) -> Dict[str, Any]:
    """
    1D Simple Linear Regression via Batch Gradient Descent on standardized x,
    returning intercept/slope in original x,y coordinates at every step so the
    UI can animate the line rotating & shifting toward the OLS solution.
    """
    n = len(x)
    x_mean = float(np.mean(x))
    x_std = float(np.std(x)) or 1.0
    y_mean = float(np.mean(y))
    y_std = float(np.std(y)) or 1.0

    xz = (x - x_mean) / x_std
    yz = (y - y_mean) / y_std
    sst = float(np.sum((y - y_mean) ** 2))

    # Exact 1D OLS
    slope_ols = float(np.sum((x - x_mean) * (y - y_mean)) / max(1e-12, np.sum((x - x_mean) ** 2)))
    intercept_ols = y_mean - slope_ols * x_mean
    yhat_ols = intercept_ols + slope_ols * x
    sse_ols = float(np.sum((y - yhat_ols) ** 2))
    mse_ols = sse_ols / n
    r2_ols = 1.0 - sse_ols / sst if sst > 1e-12 else 0.0

    w = 0.0
    b = 0.0
    steps = []
    diverged = False

    for it in range(n_iters + 1):
        pred_z = b + w * xz
        pred = pred_z * y_std + y_mean
        if not np.all(np.isfinite(pred)) or np.max(np.abs(pred)) > 1e6:
            diverged = True
            break

        # Convert back to original y = intercept_orig + slope_orig * x
        slope_orig = w * (y_std / x_std)
        intercept_orig = y_mean + b * y_std - slope_orig * x_mean

        sse = float(np.sum((y - pred) ** 2))
        if it > 0 and sse > 12.0 * max(1e-6, sst):
            diverged = True
            break
        ssr = float(np.sum((pred - y_mean) ** 2))
        mse = sse / n
        r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0

        steps.append({
            "iter": it,
            "slope": round(float(slope_orig), 6),
            "intercept": round(float(intercept_orig), 5),
            "mse": round(mse, 5),
            "sse": round(sse, 3),
            "ssr": round(ssr, 3),
            "r2": round(r2, 5),
        })

        if it < n_iters:
            err_z = pred_z - yz
            grad_w = float(np.mean(err_z * xz))
            grad_b = float(np.mean(err_z))
            w -= lr * grad_w
            b -= lr * grad_b

    return {
        "lr": lr,
        "diverged": diverged,
        "ols": {
            "slope": round(slope_ols, 6),
            "intercept": round(intercept_ols, 5),
            "mse": round(mse_ols, 5),
            "sse": round(sse_ols, 3),
            "sst": round(sst, 3),
            "r2": round(r2_ols, 5),
        },
        "steps": steps,
    }


class RegressionSuite:
    """
    Holds fitted OLS, Ridge, and Polynomial (Deg-2) linear models for all 4
    climate targets, plus complete statistical diagnostics and city reference data.
    """

    def __init__(self) -> None:
        self.feature_names: List[str] = list(FEATURE_NAMES)
        self.target_names: List[str] = list(TARGET_NAMES)
        self.target_specs: Dict[str, Dict[str, Any]] = dict(TARGET_SPECS)
        self.targets: Dict[str, Dict[str, Any]] = {}
        self.correlation_matrix: Dict[str, Any] = {}
        self.dataset_summary: Dict[str, Any] = {}
        self.city_records: List[Dict[str, Any]] = []

    def fit(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> "RegressionSuite":
        X = df[self.feature_names].to_numpy(dtype=float)
        n_total, p = X.shape

        # Stratified split by coastal so coastal risk test set is balanced
        strat = df["coastal"].to_numpy(dtype=int)
        indices = np.arange(n_total)
        idx_tr, idx_te = train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=strat
        )
        split_labels = np.array(["train"] * n_total, dtype=object)
        split_labels[idx_te] = "test"

        X_tr, X_te = X[idx_tr], X[idx_te]
        n_tr, n_te = len(X_tr), len(X_te)

        # Standardization stats from training set
        x_mean = np.mean(X_tr, axis=0)
        x_std = np.where(np.std(X_tr, axis=0) > 1e-12, np.std(X_tr, axis=0), 1.0)
        X_tr_std = (X_tr - x_mean) / x_std
        X_te_std = (X_te - x_mean) / x_std
        X_all_std = (X - x_mean) / x_std

        vifs = _compute_vifs(X_tr)

        # Store lightweight city table for frontend scatter / diagnostics / GD
        self.city_records = []
        for i in range(n_total):
            rec = {
                "city": str(df.iloc[i]["city"]),
                "state": str(df.iloc[i]["state"]),
                "coastal": int(df.iloc[i]["coastal"]),
                "split": str(split_labels[i]),
            }
            for k in self.feature_names:
                rec[k] = round(float(df.iloc[i][k]), 4)
            for t in self.target_names:
                rec[t] = round(float(df.iloc[i][t]), 4)
            self.city_records.append(rec)

        # Correlation matrix across all 10 features + 4 targets
        corr_cols = self.feature_names + self.target_names
        corr_df = df[corr_cols].corr()
        self.correlation_matrix = {
            "columns": corr_cols,
            "labels": [FEATURE_LABELS.get(c, TARGET_SPECS.get(c, {}).get("label", c)) for c in corr_cols],
            "matrix": [[round(float(v), 4) for v in row] for row in corr_df.to_numpy()],
        }

        self.dataset_summary = {
            "n_total": int(n_total),
            "n_train": int(n_tr),
            "n_test": int(n_te),
            "n_features": int(p),
            "n_observed_weather": int(df["has_observed_weather"].sum()) if "has_observed_weather" in df.columns else 0,
            "n_states": int(df["state"].nunique()),
        }

        kf = KFold(n_splits=5, shuffle=True, random_state=random_state)

        for tgt in self.target_names:
            y = df[tgt].to_numpy(dtype=float)
            y_tr, y_te = y[idx_tr], y[idx_te]
            y_mean = float(np.mean(y_tr))
            y_std = float(np.std(y_tr)) or 1.0

            # ── 1. Exact OLS via SVD/lstsq in original units ─────────────────
            X_des_tr = np.column_stack([np.ones(n_tr), X_tr])
            X_des_te = np.column_stack([np.ones(n_te), X_te])
            X_des_all = np.column_stack([np.ones(n_total), X])

            theta_ols, *_ = np.linalg.lstsq(X_des_tr, y_tr, rcond=None)
            intercept_ols = float(theta_ols[0])
            coef_ols = theta_ols[1:]

            yhat_tr = X_des_tr @ theta_ols
            yhat_te = X_des_te @ theta_ols
            yhat_all = X_des_all @ theta_ols

            tr_stats = _variance_stats(y_tr, yhat_tr, p)
            te_stats = _variance_stats(y_te, yhat_te, p)

            # Standard errors, t-stats, p-values, 95% CIs
            df_resid = max(1, n_tr - p - 1)
            sigma2 = tr_stats["sse"] / df_resid
            xtx_inv = np.linalg.pinv(X_des_tr.T @ X_des_tr)
            var_theta = np.diag(xtx_inv) * sigma2
            se_theta = np.sqrt(np.maximum(var_theta, 1e-18))
            t_stats = theta_ols / se_theta
            p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=df_resid)
            t_crit = float(stats.t.ppf(0.975, df=df_resid))

            # Overall F-statistic
            msr = tr_stats["ssr"] / max(1, p)
            mse_dof = tr_stats["sse"] / df_resid
            f_stat = float(msr / max(1e-18, mse_dof))
            f_pval = float(stats.f.sf(f_stat, p, df_resid))

            # 5-fold CV for OLS
            cv_r2_ols = []
            for cv_tr, cv_va in kf.split(X):
                Xd_tr = np.column_stack([np.ones(len(cv_tr)), X[cv_tr]])
                Xd_va = np.column_stack([np.ones(len(cv_va)), X[cv_va]])
                th, *_ = np.linalg.lstsq(Xd_tr, y[cv_tr], rcond=None)
                cv_r2_ols.append(r2_score(y[cv_va], Xd_va @ th))

            # Standardized beta* = beta_j * (sd(x_j) / sd(y))
            std_coef_ols = coef_ols * (x_std / y_std)

            coef_table = []
            # Intercept row + feature rows
            coef_table.append({
                "name": "intercept",
                "label": "Intercept (β₀)",
                "beta": round(float(intercept_ols), 6),
                "std_beta": 0.0,
                "se": round(float(se_theta[0]), 6),
                "t_stat": round(float(t_stats[0]), 3),
                "p_value": float(p_vals[0]),
                "ci_low": round(float(intercept_ols - t_crit * se_theta[0]), 6),
                "ci_high": round(float(intercept_ols + t_crit * se_theta[0]), 6),
                "vif": None,
                "sig": _significance_stars(float(p_vals[0])),
            })
            for j, fname in enumerate(self.feature_names):
                b_j = float(coef_ols[j])
                se_j = float(se_theta[j + 1])
                t_j = float(t_stats[j + 1])
                p_j = float(p_vals[j + 1])
                coef_table.append({
                    "name": fname,
                    "label": FEATURE_LABELS[fname],
                    "beta": round(b_j, 6),
                    "std_beta": round(float(std_coef_ols[j]), 4),
                    "se": round(se_j, 6),
                    "t_stat": round(t_j, 3),
                    "p_value": p_j,
                    "ci_low": round(b_j - t_crit * se_j, 6),
                    "ci_high": round(b_j + t_crit * se_j, 6),
                    "vif": vifs[j],
                    "sig": _significance_stars(p_j),
                })

            # Diagnostics for all 891 cities (leverage, studentized residuals, Cook's D, Q-Q)
            resid_all = y - yhat_all
            # Hat diagonal h_ii = x_i^T (X^T X)^-1 x_i
            h_all = np.sum((X_des_all @ xtx_inv) * X_des_all, axis=1)
            h_all = np.clip(h_all, 0.0, 0.999)
            rse = math.sqrt(sigma2)
            std_resid_all = resid_all / (rse * np.sqrt(np.maximum(1e-6, 1.0 - h_all)))
            cooks_d = (resid_all ** 2 / ((p + 1) * sigma2)) * (h_all / np.maximum(1e-6, (1.0 - h_all) ** 2))

            # Q-Q Plot quantiles on sorted standardized residuals
            sorted_idx = np.argsort(std_resid_all)
            n_q = len(std_resid_all)
            probs = (np.arange(1, n_q + 1) - 0.5) / n_q
            theo_q = stats.norm.ppf(probs)
            samp_q = std_resid_all[sorted_idx]

            # Residual histogram + normal density overlay
            counts, edges = np.histogram(resid_all, bins=22)
            norm_x = np.linspace(float(edges[0]), float(edges[-1]), 80)
            bin_width = float(edges[1] - edges[0])
            norm_y = stats.norm.pdf(norm_x, loc=0.0, scale=float(np.std(resid_all)) or 1.0) * n_total * bin_width

            # Gradient descent trace
            gd_trace = run_gradient_descent(X_tr_std, y_tr, X_te_std, y_te, lr=0.08, n_iters=120)

            ols_bundle = {
                "intercept": float(intercept_ols),
                "coef": [float(c) for c in coef_ols],
                "std_coef": [float(c) for c in std_coef_ols],
                "xtx_inv": xtx_inv,
                "sigma": float(rse),
                "t_crit": float(t_crit),
                "df_resid": int(df_resid),
                "coef_table": coef_table,
                "metrics": {
                    "n_train": n_tr,
                    "n_test": n_te,
                    "p": p,
                    "df_model": p,
                    "df_resid": df_resid,
                    "r2_train": tr_stats["r2"],
                    "adj_r2_train": tr_stats["adj_r2"],
                    "r2_test": te_stats["r2"],
                    "r2_cv_mean": round(float(np.mean(cv_r2_ols)), 5),
                    "r2_cv_std": round(float(np.std(cv_r2_ols)), 5),
                    "rmse_train": tr_stats["rmse"],
                    "rmse_test": te_stats["rmse"],
                    "mae_test": te_stats["mae"],
                    "rse": tr_stats["rse"],
                    "sst_train": tr_stats["sst"],
                    "ssr_train": tr_stats["ssr"],
                    "sse_train": tr_stats["sse"],
                    "sst_test": te_stats["sst"],
                    "ssr_test": te_stats["ssr"],
                    "sse_test": te_stats["sse"],
                    "var_total": tr_stats["var_total"],
                    "var_explained": tr_stats["var_explained"],
                    "var_unexplained": tr_stats["var_unexplained"],
                    "f_stat": round(f_stat, 3),
                    "f_pvalue": f_pval,
                },
                "diagnostics": {
                    "actual": [round(float(v), 4) for v in y],
                    "predicted": [round(float(v), 4) for v in yhat_all],
                    "residual": [round(float(v), 4) for v in resid_all],
                    "std_residual": [round(float(v), 4) for v in std_resid_all],
                    "leverage": [round(float(v), 5) for v in h_all],
                    "cooks_d": [round(float(v), 6) for v in cooks_d],
                    "qq_theoretical": [round(float(v), 4) for v in theo_q],
                    "qq_sample": [round(float(v), 4) for v in samp_q],
                    "hist_edges": [round(float(v), 4) for v in edges],
                    "hist_counts": [int(c) for c in counts],
                    "hist_norm_x": [round(float(v), 4) for v in norm_x],
                    "hist_norm_y": [round(float(v), 3) for v in norm_y],
                },
                "gd_trace": gd_trace,
            }

            # ── 2. Ridge (L2) Regression ──────────────────────────────────────
            ridge_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=np.array([0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]))),
            ])
            ridge_pipe.fit(X_tr, y_tr)
            ry_tr = ridge_pipe.predict(X_tr)
            ry_te = ridge_pipe.predict(X_te)
            ry_all = ridge_pipe.predict(X)
            r_tr_stats = _variance_stats(y_tr, ry_tr, p)
            r_te_stats = _variance_stats(y_te, ry_te, p)

            cv_r2_ridge = []
            for cv_tr, cv_va in kf.split(X):
                rp = Pipeline([
                    ("scaler", StandardScaler()),
                    ("ridge", RidgeCV(alphas=np.array([0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0]))),
                ])
                rp.fit(X[cv_tr], y[cv_tr])
                cv_r2_ridge.append(r2_score(y[cv_va], rp.predict(X[cv_va])))

            ridge_std_coef = ridge_pipe.named_steps["ridge"].coef_ / y_std
            ridge_bundle = {
                "pipeline": ridge_pipe,
                "best_alpha": float(ridge_pipe.named_steps["ridge"].alpha_),
                "std_coef": [round(float(c), 4) for c in ridge_std_coef],
                "metrics": {
                    "r2_train": r_tr_stats["r2"],
                    "adj_r2_train": r_tr_stats["adj_r2"],
                    "r2_test": r_te_stats["r2"],
                    "r2_cv_mean": round(float(np.mean(cv_r2_ridge)), 5),
                    "r2_cv_std": round(float(np.std(cv_r2_ridge)), 5),
                    "rmse_train": r_tr_stats["rmse"],
                    "rmse_test": r_te_stats["rmse"],
                    "mae_test": r_te_stats["mae"],
                    "rse": r_tr_stats["rse"],
                    "sst_train": r_tr_stats["sst"],
                    "ssr_train": r_tr_stats["ssr"],
                    "sse_train": r_tr_stats["sse"],
                    "best_alpha": float(ridge_pipe.named_steps["ridge"].alpha_),
                },
                "diagnostics": {
                    "actual": [round(float(v), 4) for v in y],
                    "predicted": [round(float(v), 4) for v in ry_all],
                    "residual": [round(float(v), 4) for v in (y - ry_all)],
                },
            }

            # ── 3. Polynomial (Degree-2) + Ridge Regression ───────────────────
            poly_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("ridge", RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]))),
            ])
            poly_pipe.fit(X_tr, y_tr)
            py_tr = poly_pipe.predict(X_tr)
            py_te = poly_pipe.predict(X_te)
            py_all = poly_pipe.predict(X)
            n_poly_feats = len(poly_pipe.named_steps["poly"].get_feature_names_out(self.feature_names))
            p_tr_stats = _variance_stats(y_tr, py_tr, n_poly_feats)
            p_te_stats = _variance_stats(y_te, py_te, n_poly_feats)

            cv_r2_poly = []
            for cv_tr, cv_va in kf.split(X):
                pp = Pipeline([
                    ("scaler", StandardScaler()),
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("ridge", RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]))),
                ])
                pp.fit(X[cv_tr], y[cv_tr])
                cv_r2_poly.append(r2_score(y[cv_va], pp.predict(X[cv_va])))

            poly_names = poly_pipe.named_steps["poly"].get_feature_names_out(self.feature_names)
            poly_coefs = poly_pipe.named_steps["ridge"].coef_ / y_std
            top_idx = np.argsort(np.abs(poly_coefs))[::-1][:10]
            top_terms = [
                {"term": str(poly_names[k]), "std_beta": round(float(poly_coefs[k]), 4)}
                for k in top_idx
            ]

            poly_bundle = {
                "pipeline": poly_pipe,
                "best_alpha": float(poly_pipe.named_steps["ridge"].alpha_),
                "n_poly_features": int(n_poly_feats),
                "top_terms": top_terms,
                "metrics": {
                    "r2_train": p_tr_stats["r2"],
                    "adj_r2_train": p_tr_stats["adj_r2"],
                    "r2_test": p_te_stats["r2"],
                    "r2_cv_mean": round(float(np.mean(cv_r2_poly)), 5),
                    "r2_cv_std": round(float(np.std(cv_r2_poly)), 5),
                    "rmse_train": p_tr_stats["rmse"],
                    "rmse_test": p_te_stats["rmse"],
                    "mae_test": p_te_stats["mae"],
                    "rse": p_tr_stats["rse"],
                    "sst_train": p_tr_stats["sst"],
                    "ssr_train": p_tr_stats["ssr"],
                    "sse_train": p_tr_stats["sse"],
                    "best_alpha": float(poly_pipe.named_steps["ridge"].alpha_),
                },
                "diagnostics": {
                    "actual": [round(float(v), 4) for v in y],
                    "predicted": [round(float(v), 4) for v in py_all],
                    "residual": [round(float(v), 4) for v in (y - py_all)],
                },
            }

            self.targets[tgt] = {
                "y_mean": round(y_mean, 4),
                "y_std": round(y_std, 4),
                "x_mean": [round(float(v), 4) for v in x_mean],
                "ols": ols_bundle,
                "ridge": ridge_bundle,
                "poly": poly_bundle,
            }

        return self

    def predict_one(self, features: Dict[str, float], model_kind: str = "ols") -> Dict[str, Dict[str, Any]]:
        """
        Predict all 4 targets for a feature dict with 95% Confidence/Prediction
        Intervals and exact linear feature attribution relative to national mean.
        """
        x_vec = np.array([float(features[k]) for k in self.feature_names], dtype=float)
        x_row = x_vec.reshape(1, -1)
        x_aug = np.concatenate([[1.0], x_vec])

        results: Dict[str, Dict[str, Any]] = {}
        for tgt in self.target_names:
            spec = self.target_specs[tgt]
            t_data = self.targets[tgt]
            ols = t_data["ols"]
            x_mean = np.array(t_data["x_mean"], dtype=float)
            y_mean = float(t_data["y_mean"])

            if model_kind == "ridge":
                y_hat = float(t_data["ridge"]["pipeline"].predict(x_row)[0])
            elif model_kind == "poly":
                y_hat = float(t_data["poly"]["pipeline"].predict(x_row)[0])
            else:
                y_hat = float(ols["intercept"] + np.dot(ols["coef"], x_vec))

            # Clamp to physical domain
            max_val = spec["multiplier"] if tgt != "temp_peak" else 50.0
            y_clamped = float(np.clip(y_hat, 0.0, max_val))
            raw_val = float(np.clip(y_clamped / spec["multiplier"], 0.0, 1.0))

            # 95% Confidence & Prediction Intervals (using OLS covariance structure)
            lev = float(max(0.0, x_aug @ ols["xtx_inv"] @ x_aug))
            sigma = ols["sigma"]
            t_crit = ols["t_crit"]
            ci_half = t_crit * sigma * math.sqrt(lev)
            pi_half = t_crit * sigma * math.sqrt(1.0 + lev)

            # Exact linear attribution: how each feature shifts y from national mean
            # For ridge/poly we still report OLS linear attribution + model residual note
            contributions = []
            for j, fname in enumerate(self.feature_names):
                delta_x = float(x_vec[j] - x_mean[j])
                contrib = float(ols["coef"][j] * delta_x)
                contributions.append({
                    "feature": fname,
                    "label": FEATURE_LABELS[fname],
                    "value": round(float(x_vec[j]), 2),
                    "mean": round(float(x_mean[j]), 2),
                    "beta": round(float(ols["coef"][j]), 5),
                    "contribution": round(contrib, 4),
                })

            results[tgt] = {
                "raw": round(raw_val, 4),
                "value": round(y_clamped, 2),
                "unclamped": round(y_hat, 2),
                "unit": spec["unit"],
                "label": spec["label"],
                "ci_low": round(max(0.0, y_clamped - ci_half), 2),
                "ci_high": round(min(max_val, y_clamped + ci_half), 2),
                "pi_low": round(max(0.0, y_clamped - pi_half), 2),
                "pi_high": round(min(max_val, y_clamped + pi_half), 2),
                "r2_test": t_data[model_kind if model_kind in ("ols", "ridge", "poly") else "ols"]["metrics"]["r2_test"],
                "y_mean": round(y_mean, 2),
                "contributions": contributions,
            }

        return results

    def get_diagnostics_payload(self, target: str, model_kind: str = "ols") -> Dict[str, Any]:
        """Return full JSON-serializable diagnostics for the web workbench."""
        if target not in self.targets:
            target = "temp_peak"
        if model_kind not in ("ols", "ridge", "poly"):
            model_kind = "ols"

        t_data = self.targets[target]
        ols = t_data["ols"]
        active = t_data[model_kind]

        return {
            "target": target,
            "target_label": self.target_specs[target]["label"],
            "unit": self.target_specs[target]["unit"],
            "model_kind": model_kind,
            "y_mean": t_data["y_mean"],
            "y_std": t_data["y_std"],
            "dataset_summary": self.dataset_summary,
            "metrics": active["metrics"],
            "ols_metrics": ols["metrics"],
            "coef_table": ols["coef_table"],
            "ridge_std_coef": t_data["ridge"]["std_coef"],
            "poly_top_terms": t_data["poly"].get("top_terms", []),
            "comparison": {
                "ols": ols["metrics"],
                "ridge": t_data["ridge"]["metrics"],
                "poly": t_data["poly"]["metrics"],
            },
            "diagnostics": {
                **ols["diagnostics"],
                "predicted": active["diagnostics"]["predicted"],
                "residual": active["diagnostics"]["residual"],
                "city": [r["city"] for r in self.city_records],
                "state": [r["state"] for r in self.city_records],
                "coastal": [r["coastal"] for r in self.city_records],
                "split": [r["split"] for r in self.city_records],
            },
            "gd_trace": ols["gd_trace"],
            "correlation_matrix": self.correlation_matrix,
            "feature_labels": FEATURE_LABELS,
        }

    def get_feature_scatter(self, target: str, feature: str) -> Dict[str, Any]:
        """Return 1D scatter X vs Y, simple OLS line, CI/PI band, and marginal stats."""
        if target not in self.targets:
            target = "temp_peak"
        if feature not in self.feature_names:
            feature = "co2_emissions"

        x = np.array([r[feature] for r in self.city_records], dtype=float)
        y = np.array([r[target] for r in self.city_records], dtype=float)
        n = len(x)
        x_mean, y_mean = float(np.mean(x)), float(np.mean(y))
        sxx = float(np.sum((x - x_mean) ** 2))
        sxy = float(np.sum((x - x_mean) * (y - y_mean)))
        slope = sxy / max(1e-12, sxx)
        intercept = y_mean - slope * x_mean
        yhat = intercept + slope * x
        resid = y - yhat
        sst = float(np.sum((y - y_mean) ** 2))
        sse = float(np.sum(resid ** 2))
        ssr = float(np.sum((yhat - y_mean) ** 2))
        r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
        r, p_val = stats.pearsonr(x, y)
        rse = math.sqrt(sse / max(1, n - 2))
        t_crit = float(stats.t.ppf(0.975, df=max(1, n - 2)))

        grid_x = np.linspace(float(np.min(x)), float(np.max(x)), 60)
        grid_y = intercept + slope * grid_x
        se_fit = rse * np.sqrt(1.0 / n + ((grid_x - x_mean) ** 2) / max(1e-12, sxx))
        se_pred = rse * np.sqrt(1.0 + 1.0 / n + ((grid_x - x_mean) ** 2) / max(1e-12, sxx))

        return {
            "target": target,
            "target_label": self.target_specs[target]["label"],
            "target_unit": self.target_specs[target]["unit"],
            "feature": feature,
            "feature_label": FEATURE_LABELS[feature],
            "n": n,
            "slope": round(float(slope), 6),
            "intercept": round(float(intercept), 4),
            "pearson_r": round(float(r), 4),
            "r2": round(float(r2), 5),
            "p_value": float(p_val),
            "rse": round(float(rse), 4),
            "sst": round(sst, 3),
            "ssr": round(ssr, 3),
            "sse": round(sse, 3),
            "points": [
                {
                    "x": round(float(x[i]), 3),
                    "y": round(float(y[i]), 3),
                    "yhat": round(float(yhat[i]), 3),
                    "resid": round(float(resid[i]), 3),
                    "city": self.city_records[i]["city"],
                    "state": self.city_records[i]["state"],
                    "coastal": self.city_records[i]["coastal"],
                }
                for i in range(n)
            ],
            "band": {
                "x": [round(float(v), 3) for v in grid_x],
                "y": [round(float(v), 4) for v in grid_y],
                "ci_low": [round(float(grid_y[i] - t_crit * se_fit[i]), 4) for i in range(len(grid_x))],
                "ci_high": [round(float(grid_y[i] + t_crit * se_fit[i]), 4) for i in range(len(grid_x))],
                "pi_low": [round(float(grid_y[i] - t_crit * se_pred[i]), 4) for i in range(len(grid_x))],
                "pi_high": [round(float(grid_y[i] + t_crit * se_pred[i]), 4) for i in range(len(grid_x))],
            },
        }

    def simulate_gd_1d(self, target: str, feature: str, lr: float = 0.08, n_iters: int = 80) -> Dict[str, Any]:
        if target not in self.targets:
            target = "temp_peak"
        if feature not in self.feature_names:
            feature = "co2_emissions"
        x = np.array([r[feature] for r in self.city_records], dtype=float)
        y = np.array([r[target] for r in self.city_records], dtype=float)
        sim = simulate_1d_gradient_descent(x, y, lr=lr, n_iters=n_iters)
        # Also run full 10-feature GD with the same lr so user can compare 1D vs 10D
        X = np.array([[r[f] for f in self.feature_names] for r in self.city_records], dtype=float)
        tr_mask = np.array([r["split"] == "train" for r in self.city_records])
        X_tr, X_te = X[tr_mask], X[~tr_mask]
        y_tr, y_te = y[tr_mask], y[~tr_mask]
        xm = np.mean(X_tr, axis=0)
        xs = np.where(np.std(X_tr, axis=0) > 1e-12, np.std(X_tr, axis=0), 1.0)
        gd_multi = run_gradient_descent((X_tr - xm) / xs, y_tr, (X_te - xm) / xs, y_te, lr=lr, n_iters=n_iters)
        return {
            "target": target,
            "target_label": self.target_specs[target]["label"],
            "target_unit": self.target_specs[target]["unit"],
            "feature": feature,
            "feature_label": FEATURE_LABELS[feature],
            "sim_1d": sim,
            "sim_multi": gd_multi,
            "points": [
                {"x": round(float(x[i]), 3), "y": round(float(y[i]), 3), "city": self.city_records[i]["city"]}
                for i in range(len(x))
            ],
        }
