"""Per-z bias of the piece-1 ARX full-gauge rollout (does it get the cold necks right?)."""
import json, numpy as np, pandas as pd
P1 = "../piece1_thermal_predictor/"
M = json.load(open(P1 + "thermal_predictor_model.json")); a = M["pole_a"]; th = M["theta_equilibrium"]
f = pd.read_csv(P1 + "thermal_frames_dataset.csv"); f = f[f.is_settled]
def teq(r):
    lt = np.clip(r.layer_time_s, .5, 15); zn = (r.z_mm - 31.6) / 13; fs = (r.fan_pct - 10) / 5
    return (th["intercept"] + th["noz_10c"]*(r.nozzle_c-260)/10 + th["fan_5pct"]*fs + th["fan_5pct_sq"]*fs**2
            + th["flow_005"]*(r.flow-1)/.05 + th["bed_10c"]*(r.bed_setpoint_c-100)/10 + th["inv_lt"]*(1/lt-1/3)
            + th["lt_s"]*(lt-3) + th["z_norm"]*zn + th["z_norm_sq"]*zn**2)
rows = []
for sid, g in f.sort_values("layer").groupby("specimen_id"):
    T = g.T_top9_roi.iloc[0]
    for i, (_, r) in enumerate(g.iterrows()):
        if i: 
            nsteps = max(1, int(round((r.layer - prev) / 2)))
            for _ in range(nsteps): T = a*T + (1-a)*teq(r)
            rows.append((sid, r.condition, r.z_mm, r.T_top9_roi, T))
        prev = r.layer
d = pd.DataFrame(rows, columns=["sid", "cond", "z", "T", "Tp"]); d["err"] = d.Tp - d["T"]
d["zone"] = np.where(d.z <= 21.4, "low neck", np.where(d.z >= 41.8, "high neck", np.where((d.z>=28)&(d.z<=35), "waist", "shoulder")))
print(d.groupby("zone").err.agg(["mean", "std", "size"]).round(2))
print("overall RMSE %.2f" % np.sqrt((d.err**2).mean()))

# ---- z-profile correction to the equilibrium: dT_eq(z) = c1*zn^3 + c2*zn^4, leave-one-specimen-out ----
d["zn"] = (d.z - 31.6) / 13
X = np.column_stack([d.zn**3, d.zn**4]); y = -d.err.values
c_all = np.linalg.lstsq(X, y, rcond=None)[0]
pred = np.zeros(len(d))
for sid in d.sid.unique():
    m = (d.sid == sid).values
    c = np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]; pred[m] = X[m] @ c
d["err_corr"] = d.err + pred
print("\ncoeffs (zn^3, zn^4):", c_all.round(3))
print(d.groupby("zone")[["err", "err_corr"]].agg(["mean", "std"]).round(2))
print("RMSE before %.2f  after (LOSO) %.2f" % (np.sqrt((d.err**2).mean()), np.sqrt((d.err_corr**2).mean())))
json.dump({"zn3": c_all[0], "zn4": c_all[1], "note": "added to ARX equilibrium; fit on full-gauge rollout residuals, LOSO-checked"},
          open("arx_z_correction.json", "w"), indent=1)
