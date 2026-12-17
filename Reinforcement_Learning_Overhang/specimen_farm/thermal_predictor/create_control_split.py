#!/usr/bin/env python3
"""Create and lock a permanent 10% whole-specimen Control / Test split.

Randomly selects ~10% of clean specimens (by whole print run, never splitting frames
of the same specimen) from conditions that have >= 2 replicates so training still
sees every condition while the control set spans diverse conditions cleanly.
Refuses to overwrite an existing split unless --force is passed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("outputs/piece1_thermal_predictor"),
    )
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_path = args.data_dir / "control_holdout_split.json"
    if out_path.exists() and not args.force:
        existing = json.loads(out_path.read_text())
        print(f"Control split already locked at {out_path} ({len(existing['control_specimens'])} control / {len(existing['train_specimens'])} train). Use --force to regenerate.")
        return 0

    df = pd.read_csv(args.data_dir / "specimen_thermal_summaries.csv")
    # Exclude truncated specimens from control set so control evaluation covers complete 66-frame runs
    full_runs = df[df["n_gauge_frames"] >= 60].copy()
    cond_counts = full_runs["condition"].value_counts()
    eligible = full_runs[full_runs["condition"].map(cond_counts) >= 2].sort_values("specimen_num")

    n_control = max(1, int(round(len(df) * args.fraction)))
    rng = np.random.default_rng(args.seed)

    # Sample whole specimens randomly without taking >1 from the same condition (diverse control set)
    perm_idx = rng.permutation(len(eligible))
    picked_sids = []
    seen_conds = set()
    for idx in perm_idx:
        row = eligible.iloc[int(idx)]
        if row["condition"] in seen_conds:
            continue
        picked_sids.append(str(row["specimen_id"]))
        seen_conds.add(str(row["condition"]))
        if len(picked_sids) == n_control:
            break

    control_set = sorted(picked_sids)
    train_set = sorted([str(s) for s in df["specimen_id"] if str(s) not in control_set])

    control_meta = (
        df[df["specimen_id"].isin(control_set)][
            ["specimen_id", "condition", "block", "nozzle_c", "fan_pct", "flow", "bed_setpoint_c", "n_settled_frames"]
        ]
        .sort_values("specimen_id")
        .to_dict(orient="records")
    )

    payload = {
        "seed": args.seed,
        "fraction_requested": args.fraction,
        "n_total": int(len(df)),
        "n_control": int(len(control_set)),
        "n_train": int(len(train_set)),
        "control_fraction_actual": round(len(control_set) / len(df), 4),
        "control_specimens": control_set,
        "train_specimens": train_set,
        "control_details": control_meta,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Locked permanent control split: {len(control_set)} control ({100*len(control_set)/len(df):.1f}%) / {len(train_set)} train -> {out_path}")
    for r in control_meta:
        print(f"  CONTROL: {r['specimen_id']} | {r['condition']:18s} | noz={r['nozzle_c']:.0f}C fan={r['fan_pct']:.0f}% flow={r['flow']:.2f} bed={r['bed_setpoint_c']:.0f}C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
