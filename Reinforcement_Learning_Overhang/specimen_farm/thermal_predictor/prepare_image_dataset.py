#!/usr/bin/env python3
"""Pack aligned 36x28 specimen-centered 2D thermal image crops for PyTorch GPU training.

Reads raw 62x80 float32 SenXor captures + thermal_frames_dataset.csv and writes a
compact compressed .npz archive containing aligned 2D crops for every gauge capture,
ready to transfer to the RTX 4070 laptop (or train locally).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

FRAME_SHAPE = (62, 80)
CROP_H, CROP_W = 36, 28   # covers full dogbone shoulders (rows) & width (cols)
HALF_H_UP, HALF_H_DN = 22, 14  # asymmetric because dogbone shoulder extends upward in frame
HALF_W = CROP_W // 2


def extract_padded_crop(img: np.ndarray, rc: int, cc: int, pad_val: float) -> np.ndarray:
    """Extract a (CROP_H, CROP_W) crop anchored at (rc, cc), padding border with bed temp."""
    out = np.full((CROP_H, CROP_W), pad_val, dtype=np.float32)
    r0, r1 = rc - HALF_H_UP, rc + HALF_H_DN
    c0, c1 = cc - HALF_W, cc + HALF_W

    sr0, sr1 = max(0, r0), min(FRAME_SHAPE[0], r1)
    sc0, sc1 = max(0, c0), min(FRAME_SHAPE[1], c1)
    dr0, dc0 = sr0 - r0, sc0 - c0
    out[dr0 : dr0 + (sr1 - sr0), dc0 : dc0 + (sc1 - sc0)] = img[sr0:sr1, sc0:sc1]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=Path("Reinforcement_Learning_Overhang/specimen_farm/trial/B20261119A"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("outputs/piece1_thermal_predictor"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data_dir / "thermal_frames_dataset.csv")
    df = df.sort_values(["specimen_num", "layer"]).reset_index(drop=True)
    cap_dir = args.batch_dir / "thermal_captures"

    crops: List[np.ndarray] = []
    # Map (specimen_id, layer) -> f32 path
    path_lookup = {}
    for sid in df["specimen_id"].unique():
        sdir = cap_dir / sid
        for f_path in sorted(sdir.glob("layer_*_frame_*.f32")):
            j_path = f_path.with_suffix(".json")
            m = json.loads(j_path.read_text())
            path_lookup[(sid, int(m["layer"]))] = f_path

    for row in df.itertuples(index=False):
        f_path = path_lookup[(row.specimen_id, int(row.layer))]
        img = np.fromfile(f_path, dtype="<f4").reshape(FRAME_SHAPE)
        crop = extract_padded_crop(img, int(row.roi_center_r), int(row.roi_center_c), float(row.T_bg))
        crops.append(crop)

    crops_arr = np.stack(crops, axis=0).astype(np.float32)  # (N, 36, 28)
    sids = sorted(df["specimen_id"].unique())
    sid_to_idx = {s: i for i, s in enumerate(sids)}

    out_path = args.data_dir / "thermal_crops_dataset.npz"
    np.savez_compressed(
        out_path,
        crops=crops_arr,
        specimen_names=np.asarray(sids),
        specimen_idx=df["specimen_id"].map(sid_to_idx).to_numpy(np.int32),
        specimen_num=df["specimen_num"].to_numpy(np.int32),
        condition=df["condition"].to_numpy(str),
        layer=df["layer"].to_numpy(np.int32),
        z_mm=df["z_mm"].to_numpy(np.float32),
        layer_time_s=df["layer_time_s"].to_numpy(np.float32),
        cap_dt_ms=df["cap_dt_ms"].to_numpy(np.float32),
        is_settled=df["is_settled"].to_numpy(bool),
        nozzle_c=df["nozzle_c"].to_numpy(np.float32),
        fan_pct=df["fan_pct"].to_numpy(np.float32),
        flow=df["flow"].to_numpy(np.float32),
        bed_setpoint_c=df["bed_setpoint_c"].to_numpy(np.float32),
        slot_x_mm=df["slot_x_mm"].to_numpy(np.float32),
        slot_y_mm=df["slot_y_mm"].to_numpy(np.float32),
        T_bg=df["T_bg"].to_numpy(np.float32),
        T_max_roi=df["T_max_roi"].to_numpy(np.float32),
        T_top9_roi=df["T_top9_roi"].to_numpy(np.float32),
        T_top25_roi=df["T_top25_roi"].to_numpy(np.float32),
        T_p95_roi=df["T_p95_roi"].to_numpy(np.float32),
        T_hot_mean=df["T_hot_mean"].to_numpy(np.float32),
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Packed {len(crops_arr)} aligned {CROP_H}x{CROP_W} crops from {len(sids)} specimens -> {out_path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
