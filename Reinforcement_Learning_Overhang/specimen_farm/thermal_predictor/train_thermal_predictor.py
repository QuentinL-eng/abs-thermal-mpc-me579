#!/usr/bin/env python3
"""Piece 1: Next-layer thermal prediction & MPC dynamics identification for B20261119A.

Trains and evaluates thermal transition models strictly using Leave-One-Specimen-Out
(LOSO) cross-validation on settled top-down SenXor frames (cap_dt >= 140 ms):
  M0. Persistence baseline:          T[k+1] = T[k]
  M1. Static Equilibrium (Ridge):    T[k]   = T_eq(u, layer_time, z, bed)
  M2. Physics State-Space ARX:       T[k+1] = a * T[k] + (1 - a) * T_eq(...)
      with exact m-step propagation across skipped unsettled frames (MPC-ready!)
  M3. Physics State-Space + Nonlinear Interactions (Ridge on expanded basis)
  M4. Nonlinear Gradient Boosting (one-step & multi-step recursive rollout)

Outputs (under --output-dir):
  - cv_metrics.csv
  - loso_specimen_errors.csv
  - thermal_predictor_model.json     (MPC-ready state-space parameters & gains)
  - figures/fig01_camera_settling_calibration.png
  - figures/fig02_condition_thermal_profiles.png
  - figures/fig03_loso_next_step_and_rollout.png
  - figures/fig04_mpc_control_sensitivities.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from extract_thermal_dataset import SETTLED_DT_MS, settling_curve

# Standardized feature definitions for equilibrium temperature T_eq(x)
BASE_EQ_FEATURES = [
    "intercept",
    "noz_10c",        # (nozzle_c - 260) / 10
    "fan_5pct",       # (fan_pct - 10) / 5
    "fan_5pct_sq",    # ((fan_pct - 10) / 5)^2  [captures MK4S low-PWM fan deadband/nonlinearity]
    "flow_005",       # (flow - 1.0) / 0.05
    "bed_10c",        # (bed_setpoint_c - 100) / 10
    "inv_lt",         # (1 / layer_time_s) - (1 / 3.0)   [deposition heat-rate proxy]
    "lt_s",           # layer_time_s - 3.0               [cooling interval]
    "z_norm",         # (z_mm - 31.6) / 13.0             [axial distance from waist]
    "z_norm_sq",      # z_norm^2
]

INTERACTION_EQ_FEATURES = BASE_EQ_FEATURES + [
    "noz_x_inv_lt",
    "fan_x_lt",
    "flow_x_inv_lt",
    "bed_x_z",
]


def build_eq_matrix(df: pd.DataFrame, with_interactions: bool = False) -> np.ndarray:
    noz = (df["nozzle_c"].to_numpy(dtype=float) - 260.0) / 10.0
    fan = (df["fan_pct"].to_numpy(dtype=float) - 10.0) / 5.0
    flow = (df["flow"].to_numpy(dtype=float) - 1.0) / 0.05
    bed = (df["bed_setpoint_c"].to_numpy(dtype=float) - 100.0) / 10.0
    lt = df["layer_time_s"].to_numpy(dtype=float)
    inv_lt = (1.0 / np.clip(lt, 0.5, 15.0)) - (1.0 / 3.0)
    lt_c = lt - 3.0
    zn = (df["z_mm"].to_numpy(dtype=float) - 31.6) / 13.0
    cols = [np.ones(len(df)), noz, fan, fan ** 2, flow, bed, inv_lt, lt_c, zn, zn ** 2]
    if with_interactions:
        cols.extend([noz * inv_lt, fan * lt_c, flow * inv_lt, bed * zn])
    return np.column_stack(cols)


def prepare_specimen_sequences(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Return sorted full-grid DataFrame per specimen (all 66 gauge captures)."""
    seqs = {}
    for sid, g in df.groupby("specimen_id", sort=True):
        seqs[sid] = g.sort_values("layer").reset_index(drop=True)
    return seqs


def fit_state_space_arx(
    seqs: Dict[str, pd.DataFrame],
    train_sids: List[str],
    with_interactions: bool = False,
    l2_reg: float = 0.5,
) -> Dict[str, object]:
    """Fit exact variable-gap discrete state-space thermal model via variable projection.

    Model on the uniform 2-layer capture grid (k = 0..65):
        T[k+1] = a * T[k] + (1 - a) * (X_eq[k+1] @ theta)

    For any fixed pole a in (0.02, 0.98), the multi-step rollout is strictly linear in
    theta, so theta*(a) has an exact closed-form Ridge solution. We optimize a globally
    in 1D via bounded Brent search.
    """
    cached = []
    for sid in train_sids:
        g = seqs[sid]
        X = build_eq_matrix(g, with_interactions=with_interactions)
        T = g["T_top9_roi"].to_numpy(dtype=float)
        settled_idx = np.where(g["is_settled"].to_numpy(dtype=bool))[0]
        if len(settled_idx) < 3:
            continue
        cached.append((X, T, settled_idx))

    n_feat = cached[0][0].shape[1]
    reg_mat = np.eye(n_feat, dtype=float) * l2_reg
    reg_mat[0, 0] = 0.0  # do not shrink intercept

    def solve_for_a(a: float) -> Tuple[float, np.ndarray]:
        phi_rows: List[np.ndarray] = []
        y_rows: List[float] = []
        w_roll = 1.0
        for X, T, s_idx in cached:
            # 1. Exact consecutive settled-to-settled transitions, variance-normalized
            #    by 1 / sqrt(1 + a^(2m)) to prevent errors-in-variables shrinkage of a
            for p_i in range(len(s_idx) - 1):
                i0, i1 = int(s_idx[p_i]), int(s_idx[p_i + 1])
                m = i1 - i0
                scale = 1.0 / np.sqrt(1.0 + (a ** (2 * m)))
                pows = (1.0 - a) * (a ** np.arange(m - 1, -1, -1, dtype=float))
                phi_rows.append(scale * (pows @ X[i0 + 1 : i1 + 1]))
                y_rows.append(scale * (T[i1] - (a ** m) * T[i0]))

            # 2. Full-trajectory output-error anchor (zero errors-in-variables bias on a)
            i_start = int(s_idx[0])
            phi_acc = np.zeros(n_feat, dtype=float)
            a_pow = 1.0
            ptr = 1
            for step in range(i_start + 1, int(s_idx[-1]) + 1):
                phi_acc = a * phi_acc + (1.0 - a) * X[step]
                a_pow *= a
                if ptr < len(s_idx) and step == int(s_idx[ptr]):
                    scale = w_roll / np.sqrt(1.0 + a_pow ** 2)
                    phi_rows.append(scale * phi_acc)
                    y_rows.append(scale * (T[step] - a_pow * T[i_start]))
                    ptr += 1

        Phi = np.vstack(phi_rows)
        y = np.asarray(y_rows, dtype=float)
        theta = np.linalg.solve(Phi.T @ Phi + reg_mat, Phi.T @ y)
        resid = Phi @ theta - y
        loss = float(np.dot(resid, resid) + l2_reg * np.dot(theta[1:], theta[1:]))
        return loss, theta

    res = minimize_scalar(lambda a: solve_for_a(float(a))[0], bounds=(0.02, 0.98), method="bounded")
    a_hat = float(res.x)
    _, theta_hat = solve_for_a(a_hat)
    feat_names = INTERACTION_EQ_FEATURES if with_interactions else BASE_EQ_FEATURES
    return {
        "a": a_hat,
        "theta": theta_hat,
        "feature_names": feat_names,
        "with_interactions": with_interactions,
    }


def rollout_state_space(
    model: Dict[str, object],
    g: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    T_start: float,
) -> np.ndarray:
    """Propagate state-space model from start_idx to end_idx (inclusive)."""
    X = build_eq_matrix(g, with_interactions=bool(model["with_interactions"]))
    T_eq = X @ np.asarray(model["theta"], dtype=float)
    a = float(model["a"])
    out = np.empty(end_idx - start_idx + 1, dtype=float)
    out[0] = float(T_start)
    for k in range(1, len(out)):
        out[k] = a * out[k - 1] + (1.0 - a) * T_eq[start_idx + k]
    return out


def fit_static_eq(seqs: Dict[str, pd.DataFrame], train_sids: List[str], alpha: float = 1.0) -> Ridge:
    X = np.vstack([build_eq_matrix(seqs[s][seqs[s]["is_settled"]]) for s in train_sids])
    y = np.concatenate([seqs[s].loc[seqs[s]["is_settled"], "T_top9_roi"].to_numpy(float) for s in train_sids])
    return Ridge(alpha=alpha, fit_intercept=False).fit(X, y)


def fit_gbr_step(seqs: Dict[str, pd.DataFrame], train_sids: List[str]) -> GradientBoostingRegressor:
    """Nonlinear 1-to-m step predictor: (T_prev, m_steps, eq_features_target) -> T_target."""
    X_rows, y_vals = [], []
    for sid in train_sids:
        g = seqs[sid]
        Xeq = build_eq_matrix(g, with_interactions=False)[:, 1:]  # drop constant
        T = g["T_top9_roi"].to_numpy(float)
        s_idx = np.where(g["is_settled"].to_numpy(bool))[0]
        for i in range(len(s_idx) - 1):
            i0, i1 = int(s_idx[i]), int(s_idx[i + 1])
            m = i1 - i0
            if m <= 6:
                X_rows.append(np.concatenate([[T[i0], float(m)], Xeq[i1]]))
                y_vals.append(T[i1])
    model = GradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=100,
        min_samples_leaf=12,
        subsample=0.8,
        random_state=42,
    )
    model.fit(np.vstack(X_rows), np.asarray(y_vals, dtype=float))
    return model


def evaluate_loso(seqs: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, dict]]:
    """Run strict Leave-One-Specimen-Out evaluation across 1-step, multi-step, and full rollouts."""
    sids = sorted(seqs.keys())

    # Collect per-evaluation-scope error records for each model
    model_names = [
        "Persistence (T[k+1]=T[k])",
        "Static Equilibrium (Ridge)",
        "State-Space ARX (MPC Linear)",
        "State-Space ARX + Interactions",
        "Gradient Boosting (Nonlinear)",
    ]
    scopes = [
        "1_step_2layers",        # exact consecutive settled frames (dz = 0.4 mm, 2 layers)
        "next_settled",          # next settled frame (1..4 steps, dz = 0.4..1.6 mm)
        "horizon_5steps_10L",    # 5-capture open-loop rollout (10 layers, 2.0 mm)
        "horizon_10steps_20L",   # 10-capture open-loop rollout (20 layers, 4.0 mm)
        "full_gauge_rollout",    # full open-loop rollout from first settled frame to L223
    ]

    errs: Dict[str, Dict[str, List[float]]] = {m: {sc: [] for sc in scopes} for m in model_names}
    trues: Dict[str, Dict[str, List[float]]] = {m: {sc: [] for sc in scopes} for m in model_names}
    preds: Dict[str, Dict[str, List[float]]] = {m: {sc: [] for sc in scopes} for m in model_names}

    per_spec_rows = []
    fold_arx_params = []
    rollout_traces: Dict[str, dict] = {}

    for hold in sids:
        train_sids = [s for s in sids if s != hold]
        g = seqs[hold]
        T = g["T_top9_roi"].to_numpy(float)
        z = g["z_mm"].to_numpy(float)
        s_idx = np.where(g["is_settled"].to_numpy(bool))[0]
        if len(s_idx) < 4:
            continue

        # Fit all models strictly on train_sids
        m_static = fit_static_eq(seqs, train_sids, alpha=1.0)
        m_arx = fit_state_space_arx(seqs, train_sids, with_interactions=False, l2_reg=0.5)
        m_arx_int = fit_state_space_arx(seqs, train_sids, with_interactions=True, l2_reg=2.0)
        m_gbr = fit_gbr_step(seqs, train_sids)
        fold_arx_params.append({"hold": hold, "a": m_arx["a"], "theta": m_arx["theta"]})

        Xeq_base = build_eq_matrix(g, with_interactions=False)
        static_pred_all = m_static.predict(Xeq_base)

        def record(mname: str, sc: str, y_true: float, y_hat: float) -> None:
            errs[mname][sc].append(y_hat - y_true)
            trues[mname][sc].append(y_true)
            preds[mname][sc].append(y_hat)

        # 1. Next settled & exact 1-step (2-layer)
        spec_1step_arx, spec_1step_pers = [], []
        ns_pairs = []
        for p_i in range(len(s_idx) - 1):
            i0, i1 = int(s_idx[p_i]), int(s_idx[p_i + 1])
            if i1 - i0 <= 4:
                ns_pairs.append((i0, i1))
        if ns_pairs:
            gbr_in = np.vstack([np.concatenate([[T[i0], float(i1 - i0)], Xeq_base[i1, 1:]]) for i0, i1 in ns_pairs])
            gbr_preds = m_gbr.predict(gbr_in)
            for (i0, i1), p_gbr in zip(ns_pairs, gbr_preds):
                gap = i1 - i0
                yt = T[i1]
                p_pers = T[i0]
                p_stat = float(static_pred_all[i1])
                p_arx = float(rollout_state_space(m_arx, g, i0, i1, T[i0])[-1])
                p_arxi = float(rollout_state_space(m_arx_int, g, i0, i1, T[i0])[-1])
                for mn, yh in zip(model_names, [p_pers, p_stat, p_arx, p_arxi, float(p_gbr)]):
                    record(mn, "next_settled", yt, yh)
                    if gap == 1:
                        record(mn, "1_step_2layers", yt, yh)
                spec_1step_arx.append(abs(p_arx - yt))
                spec_1step_pers.append(abs(p_pers - yt))

        # 2. Multi-step open-loop rollouts (batched across all start points per specimen!)
        for target_h, sc_name in [(5, "horizon_5steps_10L"), (10, "horizon_10steps_20L")]:
            h_pairs = []
            for i0 in s_idx:
                cands = s_idx[np.abs(s_idx - (i0 + target_h)) <= 1]
                if len(cands) == 0:
                    continue
                i1 = int(cands[np.argmin(np.abs(cands - (i0 + target_h)))])
                if i1 > i0:
                    h_pairs.append((int(i0), i1))
            if not h_pairs:
                continue
            # Vectorized step-by-step GBR rollout across all h_pairs simultaneously
            max_h = max(i1 - i0 for i0, i1 in h_pairs)
            t_cur = np.array([T[i0] for i0, _ in h_pairs], dtype=float)
            t_fin = np.empty(len(h_pairs), dtype=float)
            for h_step in range(1, max_h + 1):
                active = [k for k, (i0, i1) in enumerate(h_pairs) if i0 + h_step <= i1]
                if not active:
                    break
                inp = np.vstack([np.concatenate([[t_cur[k], 1.0], Xeq_base[h_pairs[k][0] + h_step, 1:]]) for k in active])
                nxt = m_gbr.predict(inp)
                for k, val in zip(active, nxt):
                    t_cur[k] = val
                    if h_pairs[k][0] + h_step == h_pairs[k][1]:
                        t_fin[k] = val
            for (i0, i1), p_gbr in zip(h_pairs, t_fin):
                yt = T[i1]
                p_pers = T[i0]
                p_stat = float(static_pred_all[i1])
                p_arx = float(rollout_state_space(m_arx, g, i0, i1, T[i0])[-1])
                p_arxi = float(rollout_state_space(m_arx_int, g, i0, i1, T[i0])[-1])
                for mn, yh in zip(model_names, [p_pers, p_stat, p_arx, p_arxi, float(p_gbr)]):
                    record(mn, sc_name, yt, yh)

        # 3. Full open-loop gauge rollout from first settled observation
        i_start, i_end = int(s_idx[0]), int(s_idx[-1])
        roll_arx = rollout_state_space(m_arx, g, i_start, i_end, T[i_start])
        roll_arxi = rollout_state_space(m_arx_int, g, i_start, i_end, T[i_start])
        roll_gbr = np.empty(i_end - i_start + 1, dtype=float)
        roll_gbr[0] = T[i_start]
        for k in range(1, len(roll_gbr)):
            roll_gbr[k] = float(m_gbr.predict([np.concatenate([[roll_gbr[k - 1], 1.0], Xeq_base[i_start + k, 1:]])])[0])

        spec_full_arx = []
        for idx in s_idx[1:]:
            k = int(idx) - i_start
            yt = T[idx]
            vals = [T[i_start], float(static_pred_all[idx]), float(roll_arx[k]), float(roll_arxi[k]), float(roll_gbr[k])]
            for mn, yh in zip(model_names, vals):
                record(mn, "full_gauge_rollout", yt, yh)
            spec_full_arx.append(abs(float(roll_arx[k]) - yt))

        rollout_traces[hold] = {
            "condition": str(g["condition"].iloc[0]),
            "nozzle_c": float(g["nozzle_c"].iloc[0]),
            "fan_pct": float(g["fan_pct"].iloc[0]),
            "flow": float(g["flow"].iloc[0]),
            "bed_c": float(g["bed_setpoint_c"].iloc[0]),
            "z_all": z[i_start : i_end + 1],
            "T_roll_arx": roll_arx,
            "T_static": static_pred_all[i_start : i_end + 1],
            "z_settled": z[s_idx],
            "T_settled": T[s_idx],
            "full_mae_arx": float(np.mean(spec_full_arx)),
        }

        per_spec_rows.append(
            {
                "specimen_id": hold,
                "condition": str(g["condition"].iloc[0]),
                "nozzle_c": float(g["nozzle_c"].iloc[0]),
                "fan_pct": float(g["fan_pct"].iloc[0]),
                "flow": float(g["flow"].iloc[0]),
                "bed_setpoint_c": float(g["bed_setpoint_c"].iloc[0]),
                "slot_y_mm": float(g["slot_y_mm"].iloc[0]),
                "n_settled": int(len(s_idx)),
                "next_settled_mae_arx_c": float(np.mean(spec_1step_arx)) if spec_1step_arx else np.nan,
                "next_settled_mae_persist_c": float(np.mean(spec_1step_pers)) if spec_1step_pers else np.nan,
                "full_rollout_mae_arx_c": float(np.mean(spec_full_arx)) if spec_full_arx else np.nan,
            }
        )

    # Summarize CV table
    cv_rows = []
    for sc in scopes:
        for mn in model_names:
            e = np.asarray(errs[mn][sc], dtype=float)
            yt = np.asarray(trues[mn][sc], dtype=float)
            mae = float(np.mean(np.abs(e)))
            rmse = float(np.sqrt(np.mean(e ** 2)))
            bias = float(np.mean(e))
            r2 = float(1.0 - np.sum(e ** 2) / np.sum((yt - np.mean(yt)) ** 2))
            cv_rows.append(
                {
                    "scope": sc,
                    "model": mn,
                    "n_eval": int(len(e)),
                    "MAE_C": mae,
                    "RMSE_C": rmse,
                    "Bias_C": bias,
                    "R2": r2,
                }
            )

    extras = {
        "fold_arx_params": fold_arx_params,
        "rollout_traces": rollout_traces,
        "parity_arx_1step": (
            np.asarray(trues["State-Space ARX (MPC Linear)"]["next_settled"]),
            np.asarray(preds["State-Space ARX (MPC Linear)"]["next_settled"]),
        ),
    }
    return pd.DataFrame(cv_rows), pd.DataFrame(per_spec_rows), extras


def make_figures(
    df: pd.DataFrame,
    cal: dict,
    cv_df: pd.DataFrame,
    spec_err_df: pd.DataFrame,
    full_arx: dict,
    extras: dict,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Fig 1: Camera settling diagnostic + representative raw vs settled trace ---
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sub = df[df["slot_y_mm"] >= 60.0]
    pts_dt, pts_r = [], []
    for _, grp in sub.groupby("specimen_id"):
        g = grp.sort_values("layer").reset_index(drop=True)
        dT = (g["T_top9_roi"] - g["T_bg"]).to_numpy(float)
        dt = g["cap_dt_ms"].to_numpy(float)
        for idx in range(1, len(g) - 1):
            if dt[idx - 1] >= 145.0 and dt[idx + 1] >= 145.0:
                ref = 0.5 * (dT[idx - 1] + dT[idx + 1])
                if ref > 20.0:
                    r = dT[idx] / ref
                    if 0.15 < r < 1.35:
                        pts_dt.append(dt[idx]); pts_r.append(r)
    ax[0].scatter(pts_dt, pts_r, s=16, alpha=0.55, color="#2a78d6", label="Bracketed frames")
    xs = np.linspace(80, 180, 200)
    ys = settling_curve(xs, cal["t0_ms"], cal["tau_ms"], cal["power_p"]) / cal["s_ref_165ms"]
    ax[0].plot(xs, ys, color="#d9480f", lw=2.2, label=f"MI48 f1=85 fit (RMSE={cal['ratio_rmse']:.3f})")
    ax[0].axvline(SETTLED_DT_MS, color="#2b8a3e", ls="--", lw=1.4, label=f"Settled cutoff ({SETTLED_DT_MS:.0f} ms)")
    ax[0].set_xlabel("Capture wait cap_dt (ms)")
    ax[0].set_ylabel("Attenuation ratio (T - bg) / (T_settled - bg)")
    ax[0].set_title("MI48 Temporal-Filter Settling Curve")
    ax[0].legend(fontsize=8.5)

    g2 = df[df["specimen_id"] == "B20261119A_T002"].sort_values("z_mm")
    ax[1].plot(g2["z_mm"], g2["T_top9_roi"], color="#adb5bd", lw=1.0, alpha=0.8, label="All raw frames (incl. <140 ms)")
    g2s = g2[g2["is_settled"]]
    ax[1].plot(g2s["z_mm"], g2s["T_top9_roi"], "o-", color="#1971c2", ms=4.5, lw=1.8, label="Settled frames (cap_dt >= 140 ms)")
    ax[1].set_xlabel("Build height z (mm)")
    ax[1].set_ylabel("Top-9 ROI Temperature (°C)")
    ax[1].set_title("Example Specimen (T002 baseline): Raw vs. Settled Signal")
    ax[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_camera_settling_calibration.png", dpi=160)
    plt.close(fig)

    # --- Fig 2: Settled thermal height profiles across Nozzle, Fan, and Flow sweeps ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    sweeps = [
        ("Nozzle Sweep (10% fan, 1.0 flow)", ["nozzle230", "nozzle240", "nozzle250", "baseline", "nozzle270", "nozzle280"], plt.cm.coolwarm),
        ("Fan Sweep (260 °C, 1.0 flow)", ["fan5", "baseline", "fan15", "fan20"], plt.cm.viridis_r),
        ("Flow Sweep (260 °C, 10% fan)", ["flow090", "flow095", "baseline", "flow105", "flow110"], plt.cm.plasma),
    ]
    z_grid = np.linspace(19.0, 44.2, 64)
    for ax_i, (title, conds, cmap) in zip(axes, sweeps):
        colors = cmap(np.linspace(0.1, 0.9, len(conds)))
        for c_name, col in zip(conds, colors):
            sub_c = df[(df["condition"] == c_name) & (df["is_settled"])]
            curves = []
            for _, g in sub_c.groupby("specimen_id"):
                g = g.sort_values("z_mm")
                if len(g) >= 5:
                    curves.append(np.interp(z_grid, g["z_mm"], g["T_top9_roi"]))
            if not curves:
                continue
            mean_c = np.mean(curves, axis=0)
            ax_i.plot(z_grid, mean_c, color=col, lw=2.0, label=f"{c_name} (n={len(curves)})")
            for cv in curves:
                ax_i.plot(z_grid, cv, color=col, lw=0.7, alpha=0.35)
        ax_i.axvspan(27.0, 36.6, color="#f1f3f5", zorder=0)
        ax_i.set_xlabel("Build height z (mm)")
        ax_i.set_title(title)
        ax_i.legend(fontsize=8, loc="lower center", ncol=2)
    axes[0].set_ylabel("Settled Top-9 ROI Temperature (°C)")
    fig.suptitle("Settled Gauge Thermal Profiles Across All 13 Conditions (shaded = narrow waist)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_condition_thermal_profiles.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: LOSO Parity + 6 unseen specimen full-gauge open-loop rollouts ---
    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 4, wspace=0.3, hspace=0.38)
    ax_p = fig.add_subplot(gs[:, 0])
    yt, yp = extras["parity_arx_1step"]
    ax_p.scatter(yt, yp, s=14, alpha=0.55, color="#1971c2")
    lo, hi = min(yt.min(), yp.min()) - 5, max(yt.max(), yp.max()) + 5
    ax_p.plot([lo, hi], [lo, hi], "k--", lw=1.0)
    r_arx = cv_df[(cv_df.scope == "next_settled") & (cv_df.model == "State-Space ARX (MPC Linear)")].iloc[0]
    r_per = cv_df[(cv_df.scope == "next_settled") & (cv_df.model == "Persistence (T[k+1]=T[k])")].iloc[0]
    ax_p.set_title(f"LOSO Next-Settled Parity\nARX MAE {r_arx.MAE_C:.2f} °C (R²={r_arx.R2:.3f})\nvs Persist {r_per.MAE_C:.2f} °C")
    ax_p.set_xlabel("Measured Settled T (°C)")
    ax_p.set_ylabel("Predicted T (°C)")

    # Pick 6 representative held-out specimens spanning nozzle, fan, flow, and 100/110 C bed
    showcase = [
        "B20261119A_T002", "B20261119A_T011", "B20261119A_T012",
        "B20261119A_T018", "B20261119A_T020", "B20261119A_T023",
    ]
    traces = extras["rollout_traces"]
    available_show = [s for s in showcase if s in traces][:6]
    for idx, sid in enumerate(available_show):
        tr = traces[sid]
        ax_r = fig.add_subplot(gs[idx // 3, 1 + (idx % 3)])
        ax_r.plot(tr["z_settled"], tr["T_settled"], "o", color="#212529", ms=3.8, label="Measured settled")
        ax_r.plot(tr["z_all"], tr["T_roll_arx"], color="#e8590c", lw=2.0, label="LOSO open-loop ARX")
        ax_r.set_title(f"{sid.split('_')[1]} ({tr['condition']}, bed {tr['bed_c']:.0f}°C)\nFull-rollout MAE: {tr['full_mae_arx']:.2f} °C", fontsize=9.5)
        ax_r.set_xlabel("z (mm)", fontsize=8.5)
        if idx % 3 == 0:
            ax_r.set_ylabel("Temp (°C)", fontsize=8.5)
        if idx == 0:
            ax_r.legend(fontsize=8)
    fig.suptitle("Strict Leave-One-Specimen-Out (LOSO) Thermal Prediction & Full Open-Loop Rollouts", y=0.99)
    fig.savefig(fig_dir / "fig03_loso_next_step_and_rollout.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 4: Learned MPC Control Sensitivities + Per-specimen LOSO MAE ---
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
    thetas = np.vstack([f["theta"] for f in extras["fold_arx_params"]])
    # Report steady-state effect of realistic actuator steps around baseline (260C, 10% fan, 1.0 flow, 100C bed)
    # Indices in BASE_EQ_FEATURES: 1=noz_10c, 2=fan_5pct, 3=fan_5pct_sq, 4=flow_005, 5=bed_10c
    def step_effects(th: np.ndarray) -> np.ndarray:
        return np.array([
            th[1],                      # Nozzle 260 -> 270 C (+10 C)
            th[2] + th[3],              # Fan 10% -> 15% (+5%, incl. fan^2)
            2.0 * th[2] + 4.0 * th[3],  # Fan 10% -> 20% (+10%, incl. fan^2)
            th[4],                      # Flow 1.00 -> 1.05 (+0.05)
            th[5],                      # Bed 100 -> 110 C (+10 C)
        ])
    gain_labels = ["Nozzle\n260→270 °C", "Fan\n10→15%", "Fan\n10→20%", "Flow\n1.00→1.05", "Bed\n100→110 °C"]
    full_gains = step_effects(full_arx["theta"])
    fold_effects = np.vstack([step_effects(th) for th in thetas])
    fold_stds = np.std(fold_effects, axis=0)
    colors = ["#e8590c", "#4dabf7", "#1971c2", "#ae3ec9", "#2b8a3e"]
    bars = ax[0].bar(gain_labels, full_gains, yerr=2.0 * fold_stds, capsize=4, color=colors, alpha=0.88)
    ax[0].axhline(0, color="k", lw=0.8)
    y_lo, y_hi = ax[0].get_ylim()
    ax[0].set_ylim(y_lo - 3.0, y_hi + 2.5)
    for bar, val, sd in zip(bars, full_gains, fold_stds):
        if val >= 0:
            ax[0].text(bar.get_x() + bar.get_width() / 2, val + 2.0 * sd + 0.5, f"{val:+.1f} °C", ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            ax[0].text(bar.get_x() + bar.get_width() / 2, val - 2.0 * sd - 0.5, f"{val:+.1f} °C", ha="center", va="top", fontsize=9, fontweight="bold")
    ax[0].set_ylabel("Steady-State ΔT (°C) from Baseline")
    ax[0].set_title(f"MPC Steady-State Control Gains (pole a = {full_arx['a']:.3f})\nError bars = ±2 SD across LOSO folds")

    se = spec_err_df.sort_values("full_rollout_mae_arx_c", ascending=False)
    y_pos = np.arange(len(se))
    ax[1].barh(y_pos, se["full_rollout_mae_arx_c"], color="#4dabf7", label="Full-gauge rollout MAE")
    ax[1].barh(y_pos, se["next_settled_mae_arx_c"], color="#1864ab", height=0.45, label="Next-settled MAE")
    ax[1].set_yticks(y_pos)
    ax[1].set_yticklabels([f"{s.split('_')[1]} ({c})" for s, c in zip(se["specimen_id"], se["condition"])], fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Held-out LOSO MAE (°C)")
    ax[1].set_title("Per-Specimen Held-Out Prediction Error")
    ax[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_mpc_control_sensitivities.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("outputs/piece1_thermal_predictor"),
        help="Directory containing thermal_frames_dataset.csv and settling_calibration.json",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data_dir / "thermal_frames_dataset.csv")
    cal = json.loads((args.data_dir / "settling_calibration.json").read_text())
    seqs = prepare_specimen_sequences(df)
    all_sids = sorted(seqs.keys())

    cv_df, spec_err_df, extras = evaluate_loso(seqs)
    full_arx = fit_state_space_arx(seqs, all_sids, with_interactions=False, l2_reg=0.5)

    # Save tables
    cv_df.to_csv(args.data_dir / "cv_metrics.csv", index=False)
    spec_err_df.to_csv(args.data_dir / "loso_specimen_errors.csv", index=False)

    # Export MPC-ready JSON artifact
    a = float(full_arx["a"])
    theta = {name: float(val) for name, val in zip(full_arx["feature_names"], full_arx["theta"])}
    steady_gains = {
        "dT_per_1C_nozzle": theta["noz_10c"] / 10.0,
        "dT_fan_10_to_15pct": theta["fan_5pct"] + theta["fan_5pct_sq"],
        "dT_fan_10_to_20pct": 2.0 * theta["fan_5pct"] + 4.0 * theta["fan_5pct_sq"],
        "dT_fan_5_to_10pct": theta["fan_5pct"] - theta["fan_5pct_sq"],
        "dT_per_0.01_flow": theta["flow_005"] / 5.0,
        "dT_per_1C_bed": theta["bed_10c"] / 10.0,
    }
    one_step_gains = {k: (1.0 - a) * v for k, v in steady_gains.items()}
    model_artifact = {
        "schema_version": 1,
        "model_type": "discrete_state_space_arx",
        "step_definition": "1 step = 2 printed layers (0.4 mm Z) in gauge section (layers 93..223)",
        "equation": "T[k+1] = a * T[k] + (1 - a) * (X_eq[k+1] @ theta)",
        "target_signal": "T_top9_roi (settled frames cap_dt_ms >= 140 ms)",
        "n_specimens": len(all_sids),
        "specimens": all_sids,
        "n_conditions": int(df["condition"].nunique()),
        "pole_a": a,
        "theta_equilibrium": theta,
        "steady_state_control_gains_C": steady_gains,
        "one_step_2layer_control_gains_C": one_step_gains,
        "settling_calibration": cal,
        "loso_cv_summary": cv_df[cv_df["model"] == "State-Space ARX (MPC Linear)"].to_dict(orient="records"),
        "known_limitations": [
            "Fitted on fixed-setting (constant nozzle/fan/flow per specimen) OFAT sweeps.",
            "Steady-state control gains and height/layer-time dynamics are identified; mid-print actuator lag (nozzle heater lag, fan transient) still needs 2-3 step-response prints before live closed-loop MPC.",
            "Trained on settled top-down SenXor frames (cap_dt >= 140 ms) to avoid MI48 f1=85 temporal-filter attenuation.",
        ],
    }
    (args.data_dir / "thermal_predictor_model.json").write_text(json.dumps(model_artifact, indent=2) + "\n")

    make_figures(df, cal, cv_df, spec_err_df, full_arx, extras, args.data_dir / "figures")

    # Print clean summary report to stdout
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 10)
    print("\n=== LEAVE-ONE-SPECIMEN-OUT (LOSO) CROSS-VALIDATION ===")
    print(cv_df.round(3).to_string(index=False))
    print(f"\n=== FULL-DATA MPC STATE-SPACE ARX (n={len(all_sids)} specimens) ===")
    print(f"Discrete pole a = {a:.4f} (1 - a = {1 - a:.4f}, effective decay ~ {-2 / np.log(a):.1f} layers)")
    print("Steady-state equilibrium gains (around baseline 260 C / 10% fan / 1.0 flow):")
    print(f"  Nozzle 260->270 C (+10 C) -> {theta['noz_10c']:+.2f} C  ({steady_gains['dT_per_1C_nozzle']:+.3f} C / C)")
    print(f"  Fan    5->10%     (+5%)   -> {steady_gains['dT_fan_5_to_10pct']:+.2f} C  (MK4S low-PWM deadband)")
    print(f"  Fan    10->15%    (+5%)   -> {steady_gains['dT_fan_10_to_15pct']:+.2f} C")
    print(f"  Fan    10->20%    (+10%)  -> {steady_gains['dT_fan_10_to_20pct']:+.2f} C")
    print(f"  Flow   1.00->1.05 (+0.05) -> {theta['flow_005']:+.2f} C  ({steady_gains['dT_per_0.01_flow']:+.3f} C / 0.01)")
    print(f"  Bed    100->110 C (+10 C) -> {theta['bed_10c']:+.2f} C  ({steady_gains['dT_per_1C_bed']:+.3f} C / C)")
    print(f"\nSaved model & figures to {args.data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
