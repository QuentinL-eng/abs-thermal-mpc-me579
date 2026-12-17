#!/usr/bin/env python3
"""Extract top-down thermal features for B20261119A specimen-farm captures.

Reads raw 62x80 float32 SenXor frames (.f32 + .json) synced from the Pi along with
batch_manifest.json, automatically locates each specimen's top-down ROI center,
computes per-capture physical features (specimen temperatures, bed background,
measured layer time, capture settling delay, bed slot coordinates), and exports:
  - thermal_frames_dataset.csv       (all gauge-section captures)
  - specimen_thermal_summaries.csv   (one row per specimen, ready for Piece 2 UTS join)
  - settling_calibration.json        (MI48 f1=85 temporal settling curve diagnostics)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

FRAME_SHAPE = (62, 80)
GAUGE_MIN_LAYER = 93
GAUGE_MIN_FRAMES = 60
SETTLED_DT_MS = 140.0
ABS_TG_C = 105.0  # nominal ABS glass transition for thermal exposure proxy


def parse_condition(planned_condition: str) -> Tuple[str, float, float, float]:
    """Parse condition label, nozzle (C), fan (%), and flow multiplier."""
    cond_name = planned_condition.split(":")[0].split()[0].strip()
    noz_m = re.search(r"(\d+(?:\.\d+)?)\s*C", planned_condition)
    fan_m = re.search(r"fan\s+(\d+(?:\.\d+)?)\s*%", planned_condition)
    flow_m = re.search(r"flow\s+(\d+(?:\.\d+)?)", planned_condition)
    if not (noz_m and fan_m and flow_m):
        raise ValueError(f"Could not parse planned_condition: {planned_condition!r}")
    return cond_name, float(noz_m.group(1)), float(fan_m.group(1)), float(flow_m.group(1))


def settling_curve(dt_ms: np.ndarray, t0: float, tau: float, p: float) -> np.ndarray:
    """Saturating stretched-exponential step response s(dt) in (0, 1]."""
    x = np.maximum(0.0, np.asarray(dt_ms, dtype=float) - t0) / max(tau, 1e-6)
    return 1.0 - np.exp(-(x ** p))


def fit_settling_curve(df: pd.DataFrame, temp_col: str = "T_top9_roi") -> Dict[str, float]:
    """Fit unbiased MI48 camera settling ratio (T - bg) / (T_settled - bg) vs cap_dt.

    Uses only interior frames whose immediate neighbors (k-1 and k+1) are both settled
    (cap_dt >= 145 ms) and excludes front-edge slots (slot_y < 60) where the MI48
    temporal filter resets faster due to off-bed cold air during travel.
    """
    pts_dt: List[float] = []
    pts_ratio: List[float] = []

    sub = df[df["slot_y_mm"] >= 60.0] if (df["slot_y_mm"] >= 60.0).any() else df
    for _, grp in sub.groupby("specimen_id"):
        g = grp.sort_values("layer").reset_index(drop=True)
        dT = (g[temp_col] - g["T_bg"]).to_numpy(dtype=float)
        dt = g["cap_dt_ms"].to_numpy(dtype=float)
        z = g["z_mm"].to_numpy(dtype=float)
        for idx in range(1, len(g) - 1):
            if (z[idx + 1] - z[idx - 1]) > 1.2:
                continue
            if dt[idx - 1] >= 145.0 and dt[idx + 1] >= 145.0:
                ref = 0.5 * (dT[idx - 1] + dT[idx + 1])
                if ref > 20.0:
                    ratio = dT[idx] / ref
                    if 0.15 < ratio < 1.35:
                        pts_dt.append(float(dt[idx]))
                        pts_ratio.append(float(ratio))

    if len(pts_dt) < 20:
        raise ValueError(f"Too few bracketed settling pairs ({len(pts_dt)}) to calibrate camera lag")

    x = np.asarray(pts_dt, dtype=float)
    y = np.asarray(pts_ratio, dtype=float)
    popt, _ = curve_fit(
        settling_curve,
        x,
        y,
        p0=[60.0, 60.0, 1.5],
        bounds=([0.0, 5.0, 0.5], [85.0, 200.0, 4.0]),
        maxfev=10000,
    )
    t0, tau, p = [float(v) for v in popt]
    s_ref = float(settling_curve(np.array([165.0]), t0, tau, p)[0])
    pred = np.clip(settling_curve(x, t0, tau, p) / s_ref, 0.2, 1.05)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return {
        "t0_ms": t0,
        "tau_ms": tau,
        "power_p": p,
        "s_ref_165ms": s_ref,
        "settled_threshold_ms": SETTLED_DT_MS,
        "n_pairs": len(pts_dt),
        "ratio_rmse": rmse,
        "temp_col": temp_col,
    }


def extract_specimen(
    spec_dir: Path,
    meta_entry: dict,
    retry_slot: Tuple[float, float] | None = None,
) -> pd.DataFrame | None:
    """Extract per-capture ROI features for one specimen directory."""
    sid = meta_entry["specimen_id"]
    cond_name, noz, fan, flow = parse_condition(meta_entry["planned_condition"])
    bed_c = float(meta_entry.get("bed_c", 100.0))
    block = int(meta_entry.get("block", 0))
    status = meta_entry.get("status", "unknown")
    slot_xy = retry_slot if retry_slot is not None else (meta_entry.get("slot_center_xy_mm") or [125.0, 105.0])
    slot_x, slot_y = float(slot_xy[0]), float(slot_xy[1])

    f32s = sorted(spec_dir.glob("layer_*_frame_*.f32"))
    jsons = sorted(spec_dir.glob("layer_*_frame_*.json"))
    if len(f32s) != len(jsons) or len(f32s) < GAUGE_MIN_FRAMES:
        return None

    imgs: List[np.ndarray] = []
    metas: List[dict] = []
    for f_path, j_path in zip(f32s, jsons):
        m = json.loads(j_path.read_text())
        if int(m.get("layer", 0)) < GAUGE_MIN_LAYER:
            continue
        arr = np.fromfile(f_path, dtype="<f4")
        if arr.size != FRAME_SHAPE[0] * FRAME_SHAPE[1]:
            continue
        imgs.append(arr.reshape(FRAME_SHAPE))
        metas.append(m)

    if len(imgs) < GAUGE_MIN_FRAMES:
        return None

    dts = np.array(
        [(m["frame_received_monotonic_ns"] - m["capture_started_monotonic_ns"]) / 1e6 for m in metas],
        dtype=float,
    )

    # Locate specimen center robustly from settled frames (handles T001 X155 offset & all grid slots)
    settled_mask = dts >= SETTLED_DT_MS
    if settled_mask.sum() < 5:
        settled_mask = dts >= 130.0
    if settled_mask.sum() < 5:
        settled_mask = np.ones(len(imgs), dtype=bool)
    mean_settled = np.mean([im for im, ok in zip(imgs, settled_mask) if ok], axis=0)
    # Reject bare-bed / detached specimens (use 75th percentile as bed proxy so off-bed edges at X=36 don't fool check)
    bed_ref = float(np.percentile(mean_settled, 75))
    if float(np.max(mean_settled) - bed_ref) < 18.0 or float(np.max(mean_settled)) < 118.0:
        return None

    r_center, c_center = [int(v) for v in np.unravel_index(np.argmax(mean_settled), FRAME_SHAPE)]

    # Specimen ROI covers the full dogbone width along rows and cross-section along cols
    r0, r1 = max(0, r_center - 20), min(FRAME_SHAPE[0], r_center + 14)
    c0, c1 = max(0, c_center - 12), min(FRAME_SHAPE[1], c_center + 13)
    bg_mask = np.ones(FRAME_SHAPE, dtype=bool)
    bg_mask[r0:r1, c0:c1] = False

    # Detect mid-print detachment: once print drops to bare bed (< bg_p75 + 7 C)
    # and NEVER recovers above bg_p75 + 15 C for the rest of the print.
    detached_at_k = None
    settled_excess = []
    for k, (im, dt_ms) in enumerate(zip(imgs, dts)):
        if dt_ms >= SETTLED_DT_MS:
            roi_top9 = float(np.mean(np.sort(im[r0:r1, c0:c1].ravel())[-9:]))
            bg_p75 = float(np.percentile(im[bg_mask], 75))
            settled_excess.append((k, roi_top9 - bg_p75))
    for idx_s, (k, exc) in enumerate(settled_excess):
        if k >= 10 and exc < 7.0:
            rem = [e for _, e in settled_excess[idx_s:]]
            if len(rem) >= 3 and max(rem) < 10.0:
                detached_at_k = k
                break

    if detached_at_k is not None:
        if detached_at_k < 25:
            return None
        imgs = imgs[:detached_at_k]
        metas = metas[:detached_at_k]
        dts = dts[:detached_at_k]
        status = "detached_mid_gauge_truncated"

    wall_s = np.array([m["saved_wall_time_ns"] / 1e9 for m in metas], dtype=float)
    layers = np.array([int(m["layer"]) for m in metas], dtype=int)
    layer_dt = np.full(len(metas), np.nan, dtype=float)
    if len(metas) > 1:
        d_layers = np.maximum(np.diff(layers), 1)
        per_layer = np.clip(np.diff(wall_s) / d_layers, 0.5, 15.0)
        layer_dt[1:] = per_layer
        layer_dt[0] = per_layer[0]

    records = []
    for k, (im, m, dt_ms) in enumerate(zip(imgs, metas, dts)):
        roi = im[r0:r1, c0:c1]
        bg = float(np.median(im[bg_mask]))
        flat_roi = np.sort(roi.ravel())
        t_max = float(flat_roi[-1])
        t_top5 = float(np.mean(flat_roi[-5:]))
        t_top9 = float(np.mean(flat_roi[-9:]))
        t_top25 = float(np.mean(flat_roi[-25:]))
        t_p95 = float(np.percentile(flat_roi, 95))

        pr, pc = [int(v) for v in np.unravel_index(np.argmax(roi), roi.shape)]
        p3 = roi[max(0, pr - 1) : min(roi.shape[0], pr + 2), max(0, pc - 1) : min(roi.shape[1], pc + 2)]
        t_peak3x3 = float(np.mean(p3))

        hot_px = roi[roi > (bg + 15.0)]
        hot_area = int(hot_px.size)
        t_hot_mean = float(np.mean(hot_px)) if hot_area > 0 else bg

        temps = m.get("temperatures") or {}
        tool_actual = (temps.get("tool0") or {}).get("actual")
        bed_actual = (temps.get("bed") or {}).get("actual")

        records.append(
            {
                "specimen_id": sid,
                "specimen_num": int(re.search(r"T(\d+)$", sid).group(1)),
                "condition": cond_name,
                "block": block,
                "status": status,
                "valid_for_tensile": status not in ("failed_exclude_tensile", "detached_mid_gauge_truncated"),
                "nozzle_c": noz,
                "fan_pct": fan,
                "flow": flow,
                "bed_setpoint_c": bed_c,
                "slot_x_mm": slot_x,
                "slot_y_mm": slot_y,
                "layer": int(m["layer"]),
                "z_mm": float(m["z_mm"]),
                "capture_idx": k,
                "wall_time_s": float(wall_s[k] - wall_s[0]),
                "layer_time_s": float(layer_dt[k]),
                "cap_dt_ms": float(dt_ms),
                "is_settled": bool(dt_ms >= SETTLED_DT_MS),
                "roi_center_r": r_center,
                "roi_center_c": c_center,
                "peak_r": r0 + pr,
                "peak_c": c0 + pc,
                "T_bg": bg,
                "T_max_roi": t_max,
                "T_top5_roi": t_top5,
                "T_top9_roi": t_top9,
                "T_top25_roi": t_top25,
                "T_p95_roi": t_p95,
                "T_peak3x3_roi": t_peak3x3,
                "T_hot_mean": t_hot_mean,
                "hot_area_px": hot_area,
                "hotend_actual_c": float(tool_actual) if tool_actual is not None else np.nan,
                "bed_actual_c": float(bed_actual) if bed_actual is not None else np.nan,
            }
        )

    return pd.DataFrame(records)


def build_specimen_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-specimen settled thermal features (ready for Piece 2 UTS join)."""
    rows = []
    for sid, g in df.groupby("specimen_id", sort=True):
        g = g.sort_values("z_mm")
        gs = g[g["is_settled"]].sort_values("z_mm")
        if len(gs) < 5:
            continue

        # Linearly interpolate settled trajectory onto the uniform 66-capture gauge grid for unbiased integral features
        z_grid = g["z_mm"].to_numpy(dtype=float)
        t_interp = np.interp(z_grid, gs["z_mm"].to_numpy(dtype=float), gs["T_top9_roi"].to_numpy(dtype=float))
        waist_mask = (z_grid >= 27.0) & (z_grid <= 36.6)
        dt_step_s = g["layer_time_s"].to_numpy(dtype=float) * 2.0
        dose_tg_c_s = float(np.sum(np.maximum(0.0, t_interp - ABS_TG_C) * dt_step_s))

        waist_s = gs[(gs["z_mm"] >= 27.0) & (gs["z_mm"] <= 36.6)]
        rows.append(
            {
                "specimen_id": sid,
                "specimen_num": int(g["specimen_num"].iloc[0]),
                "condition": g["condition"].iloc[0],
                "block": int(g["block"].iloc[0]),
                "valid_for_tensile": bool(g["valid_for_tensile"].iloc[0]),
                "nozzle_c": float(g["nozzle_c"].iloc[0]),
                "fan_pct": float(g["fan_pct"].iloc[0]),
                "flow": float(g["flow"].iloc[0]),
                "bed_setpoint_c": float(g["bed_setpoint_c"].iloc[0]),
                "slot_x_mm": float(g["slot_x_mm"].iloc[0]),
                "slot_y_mm": float(g["slot_y_mm"].iloc[0]),
                "n_gauge_frames": int(len(g)),
                "n_settled_frames": int(len(gs)),
                "T_bg_median_c": float(g["T_bg"].median()),
                "T_settled_gauge_mean_c": float(np.mean(t_interp)),
                "T_settled_gauge_p90_c": float(np.percentile(t_interp, 90)),
                "T_settled_gauge_std_c": float(np.std(t_interp)),
                "T_settled_waist_mean_c": float(np.mean(t_interp[waist_mask])),
                "T_settled_waist_max_c": float(np.max(t_interp[waist_mask])),
                "T_settled_waist_obs_mean_c": float(waist_s["T_top9_roi"].mean()) if len(waist_s) else np.nan,
                "thermal_dose_above_105C_Cs": dose_tg_c_s,
                "mean_layer_time_s": float(g["layer_time_s"].mean()),
                "waist_layer_time_s": float(g.loc[waist_mask, "layer_time_s"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("specimen_num").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=Path("Reinforcement_Learning_Overhang/specimen_farm/trial/B20261119A"),
        help="Path to batch directory containing batch_manifest.json and thermal_captures/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/piece1_thermal_predictor"),
        help="Directory to write extracted CSVs and settling calibration JSON",
    )
    args = parser.parse_args()

    manifest = json.loads((args.batch_dir / "batch_manifest.json").read_text())
    retry_path = args.batch_dir / "retry_slots.json"
    retry_map: Dict[str, Tuple[float, float]] = {}
    if retry_path.exists():
        for rec in json.loads(retry_path.read_text()).get("used", []):
            slot = rec.get("slot")
            if slot and len(slot) == 2:
                retry_map[rec["specimen_id"]] = (float(slot[0]), float(slot[1]))
    cap_dir = args.batch_dir / "thermal_captures"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    skipped = []
    truncated = []
    for entry in manifest["specimens"]:
        sid = entry["specimen_id"]
        sdir = cap_dir / sid
        if not sdir.is_dir():
            continue
        sdf = extract_specimen(sdir, entry, retry_slot=retry_map.get(sid))
        if sdf is None:
            skipped.append(sid)
        else:
            if sdf["status"].iloc[0] == "detached_mid_gauge_truncated":
                truncated.append((sid, len(sdf)))
            dfs.append(sdf)

    if not dfs:
        raise RuntimeError(f"No valid complete specimens found under {cap_dir}")

    df = pd.concat(dfs, ignore_index=True)
    cal = fit_settling_curve(df, temp_col="T_top9_roi")
    summaries = build_specimen_summaries(df)

    df.to_csv(args.output_dir / "thermal_frames_dataset.csv", index=False)
    summaries.to_csv(args.output_dir / "specimen_thermal_summaries.csv", index=False)
    (args.output_dir / "settling_calibration.json").write_text(json.dumps(cal, indent=2) + "\n")

    print(f"Extracted {len(dfs)} complete specimens ({len(df)} gauge frames, "
          f"{int(df['is_settled'].sum())} settled >= {SETTLED_DT_MS:.0f} ms) across {df['condition'].nunique()} conditions.")
    if skipped:
        print(f"Skipped incomplete/invalid directories: {skipped}")
    print(f"MI48 settling curve (slot_y>=60): t0={cal['t0_ms']:.2f} ms, tau={cal['tau_ms']:.2f} ms, p={cal['power_p']:.2f} "
          f"(n={cal['n_pairs']} pairs, ratio RMSE={cal['ratio_rmse']:.3f})")
    print(f"Saved dataset to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
