"""Join bend-test results (TensileData zip, 2026-12-05) with B20261119A print settings + thermal history."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ranked = Path(sys.argv[1])               # ranked_results.csv from the bend-test analysis
r = pd.read_csv(ranked)
r = r[r["Test"] == "SIDEWAYS_FOLD_Y"].copy()
r = r[pd.to_numeric(r["SampleID"], errors="coerce").notna()]
r["specimen_num"] = r["SampleID"].astype(int)

s = pd.read_csv(ROOT / "piece1_thermal_predictor/specimen_thermal_summaries.csv")
f = pd.read_csv(ROOT / "piece1_thermal_predictor/thermal_frames_dataset.csv")
f = f[f["is_settled"]]
# per-specimen gauge statistics from settled frames
g = f.groupby("specimen_num")
feat = pd.DataFrame({
    "T_gauge_mean": g["T_top9_roi"].mean(),
    "T_gauge_min": g["T_top9_roi"].min(),
    "T_gauge_p10": g["T_top9_roi"].quantile(0.10),
    "T_gauge_max": g["T_top9_roi"].max(),
    "T_gauge_range": g["T_top9_roi"].max() - g["T_top9_roi"].min(),
    "n_settled": g.size(),
}).reset_index()
lo = f[f.z_mm <= 21.4].groupby("specimen_num").T_top9_roi.mean().rename("T_end_low")    # lower neck
hi = f[f.z_mm >= 41.8].groupby("specimen_num").T_top9_roi.mean().rename("T_end_high")   # upper neck
feat = feat.merge(lo, on="specimen_num").merge(hi, on="specimen_num")
feat["T_end"] = feat[["T_end_low", "T_end_high"]].min(axis=1)                            # coldest neck
d = (r[["specimen_num", "Bend_Index", "Peak_Load_rel", "Disp_at_Peak_mm", "Energy_Index",
        "Fracture_Detected", "QC_Status", "SNR"]]
     .merge(s, on="specimen_num", how="left").merge(feat, on="specimen_num", how="left"))
d.to_csv("strength_thermal_dataset.csv", index=False)
print(d.shape, "missing thermal:", d["condition"].isna().sum())
