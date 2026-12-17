#!/usr/bin/env python3
"""Diagnosis + schedule design for batch B20261207D.  python3 design_next_batch.py  (~1 min)

1. Thermal check: corrected-ARX predictions (mpc_strength.py plant) vs realised IR per arm of B20261206C.
2. Strength: regressions on the 25 primary coupons of tensile_MPC1 + the 46-coupon B20261119A set.
3. Push schedules (flow 1.10, the injector's ceiling):
     pc110 = constant, fan 5 %, nozzle chosen so the bias-corrected waist = the realised best-constant waist;
     pm110 = same waist setting + neck heating (mpc_strength.run_mpc with U_HOME = pc110 setting).
   So bc110 / mpc110 / pc110 / pm110 form a 2 x 2 (fan 12 vs 5) x (neck heating off / on) at flow 1.10.
Writes schedule_push_constant.csv, schedule_push_mpc.csv, diagnosis.json, thermal_check.csv,
predicted_profiles.csv, design_overview.png, power.csv in this folder.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd


class _Fit:                                   # minimal OLS + HC3 (statsmodels not installed)
    def __init__(self, f, df):
        y, rhs = [t.strip() for t in f.split("~")]; xs = [t.strip() for t in rhs.split("+")]
        d = df[[y] + xs].dropna(); X = np.column_stack([np.ones(len(d))] + [d[x].astype(float) for x in xs]); Y = d[y].values
        b = np.linalg.lstsq(X, Y, rcond=None)[0]; e = Y - X @ b; XtXi = np.linalg.inv(X.T @ X)
        h = np.einsum("ij,jk,ik->i", X, XtXi, X); meat = X.T @ (X * (e ** 2 / (1 - h) ** 2)[:, None])
        se = np.sqrt(np.diag(XtXi @ meat @ XtXi)); from scipy import stats as st
        names = ["Intercept"] + xs; dfree = len(Y) - X.shape[1]
        self.params = pd.Series(b, names); self.nobs = len(Y)
        self.pvalues = pd.Series(2 * st.t.sf(np.abs(b / se), dfree), names)
        tq = st.t.ppf(0.975, dfree); self._ci = pd.DataFrame({0: b - tq * se, 1: b + tq * se}, index=names)
        self.rsquared = 1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    def conf_int(self): return self._ci


class smf:
    @staticmethod
    def ols(f, df):
        class _R:
            def fit(self, cov_type=None): return _Fit(f, df)
        return _R()

HERE = Path(__file__).resolve().parent; MPC = HERE.parent
sys.path.insert(0, str(MPC))
import mpc_strength as ms                      # imports only (main() not run)

OUT = {}
pc = pd.read_csv(MPC.parent / "tensile_MPC1/analysis/per_coupon_results.csv")
prim = pc[pc.include_primary].copy()
Z, K = ms.Z, ms.K
LOWN, HIGHN = Z <= 21.4, Z >= 41.8


def summ(T):
    return dict(neck_low=T[LOWN].mean(), waist=T[ms.WAIST].mean(), neck_high=T[HIGHN].mean())


# ---------------- 1. thermal check ----------------
uC = np.array([256.0, 12.0, 1.10, 100.0]); ms.U_HOME = uC.copy()
Tb, _ = ms.run_const(ms.BASE); Tc, _ = ms.run_const(uC)
Tm = pd.read_csv(MPC / "schedule_mpc_nozzle_fan.csv").query("phase=='gauge'").T_pred_c.values
pred = {"baseline": summ(Tb), "best_constant": summ(Tc), "mpc": summ(Tm)}
rows = []
for arm, p in pred.items():
    m = pc[(pc.model == "Claude") & (pc.arm == arm)]
    for k in ("neck_low", "waist", "neck_high"):
        col = {"neck_low": "T_neck_low", "waist": "T_waist", "neck_high": "T_neck_high"}[k]
        rows.append(dict(arm=arm, zone=k, predicted=round(p[k], 1), realised_mean=round(m[col].mean(), 1),
                         realised_sd=round(m[col].std(), 1), n=int(m[col].notna().sum()),
                         bias_pred_minus_real=round(p[k] - m[col].mean(), 1)))
tc = pd.DataFrame(rows); tc.to_csv(HERE / "thermal_check.csv", index=False)
print(tc.to_string(index=False))
bias = tc.set_index(["arm", "zone"]).bias_pred_minus_real
B_CONST = float(np.mean([bias["baseline", "waist"], bias["best_constant", "waist"]]))
B_MPC = float(bias["mpc", "waist"])
OUT["waist_bias_const"] = B_CONST; OUT["waist_bias_mpc"] = B_MPC
# neck gain (MPC minus best constant), predicted vs realised
for k in ("neck_low", "neck_high"):
    OUT[f"{k}_gain_pred"] = pred["mpc"][k] - pred["best_constant"][k]
    OUT[f"{k}_gain_real"] = float(tc.query(f"arm=='mpc' and zone=='{k}'").realised_mean.iloc[0]
                                  - tc.query(f"arm=='best_constant' and zone=='{k}'").realised_mean.iloc[0])

# ---------------- 2. strength regressions ----------------
claude = prim[prim.model == "Claude"].copy()
base_new = claude[claude.arm == "baseline"].peak_load.mean()
prim["rel"] = prim.peak_load / base_new                          # relative to own-batch baseline
prim["dw"] = prim.T_waist - 202; prim["dw2"] = prim.dw ** 2
prim["neck"] = prim.T_coldest_neck_f; prim["mpc"] = prim.arm.isin(["mpc", "mpc_ol_t175", "mpc_cl_t175"]).astype(int)
regs = {}
for f in ["rel ~ flow", "rel ~ flow + dw2", "rel ~ flow + dw2 + neck", "rel ~ flow + T_waist", "rel ~ flow + dw2 + mpc"]:
    r = smf.ols(f, prim).fit(cov_type="HC3")
    regs[f] = {k: [round(float(r.params[k]), 5), [round(float(x), 5) for x in r.conf_int().loc[k]], round(float(r.pvalues[k]), 4)]
               for k in r.params.index if k != "Intercept"} | {"r2": round(float(r.rsquared), 3), "n": int(r.nobs)}
# within flow-1.10 Claude coupons: is there any waist-T or neck slope?
c11 = prim[(prim.model == "Claude") & (prim.flow == 1.1)]
for f in ["rel ~ T_waist", "rel ~ neck", "rel ~ mpc"]:
    r = smf.ols(f, c11).fit(cov_type="HC3")
    k = r.params.index[1]
    regs["flow1.10 only: " + f] = {k: [round(float(r.params[k]), 5), [round(float(x), 5) for x in r.conf_int().loc[k]], round(float(r.pvalues[k]), 4)], "n": int(r.nobs)}
# legacy B20261119A set (constant prints), relative to its baseline
D = ms.D.copy(); D["rel"] = D.Peak_Load_rel / D[D.condition == "baseline"].Peak_Load_rel.mean()
D["dw2"] = (D.T_settled_waist_mean_c - 202) ** 2; D["fanc"] = D.fan_pct - 10
for f in ["rel ~ flow + fanc + dw2", "rel ~ flow + fanc + dw2 + T_end"]:
    r = smf.ols(f, D).fit(cov_type="HC3")
    regs["B20261119A: " + f] = {k: [round(float(r.params[k]), 5), [round(float(x), 5) for x in r.conf_int().loc[k]], round(float(r.pvalues[k]), 4)]
                               for k in r.params.index if k != "Intercept"} | {"r2": round(float(r.rsquared), 3), "n": int(r.nobs)}
OUT["regressions"] = regs
for k, v in regs.items(): print(k, v)

# ---------------- 3. push schedules ----------------
target_real = float(claude[claude.arm == "best_constant"].T_waist.mean())   # realised BC waist, ~200 C
OUT["waist_target_realised"] = target_real
best = None
for noz in np.arange(240, 281, 1.0):
    u = np.array([noz, 5.0, 1.10, 100.0]); T, _ = ms.run_const(u)
    err = abs(T[ms.WAIST].mean() - B_CONST - target_real)
    if best is None or err < best[0]: best = (err, u, T)
uP, TP = best[1], best[2]
print("push constant:", uP, "model waist", TP[ms.WAIST].mean().round(1), "bias-corrected", (TP[ms.WAIST].mean() - B_CONST).round(1))
ms.U_HOME = uP.copy()
T_ref = np.full(K, target_real + B_MPC)                   # model target that realises ~target at the waist
lo, hi, free = np.r_[ms.LO[:3], 100.0], np.r_[ms.HI[:3], 100.0], [0, 1]
lo[2] = hi[2] = 1.10
U_pre = ms.precondition(T_ref, lo, hi, free, uP)
TM, UM = ms.run_mpc(U_pre, T_ref, lo, hi, free, cam_sd=0)
print("push MPC precondition", U_pre, "waist model", TM[ms.WAIST].mean().round(1))
pre_layers = ms.LAYERS[0] - 2 * np.arange(ms.PRE_STEPS, 0, -1)
pcs = pd.DataFrame({"layer": np.r_[pre_layers, ms.LAYERS], "phase": ["pre"] * ms.PRE_STEPS + ["gauge"] * K,
                    "nozzle_c": uP[0], "fan_pct": uP[1], "flow": 1.10, "speed_pct": 100.0,
                    "T_pred_c": np.r_[[np.nan] * ms.PRE_STEPS, TP.round(1)]})
pcs.to_csv(HERE / "schedule_push_constant.csv", index=False)
pre = pd.DataFrame({"layer": pre_layers, "phase": "pre", "nozzle_c": round(U_pre[0]), "fan_pct": round(U_pre[1]),
                    "flow": 1.10, "speed_pct": 100.0})
pms = pd.DataFrame({"layer": ms.LAYERS, "phase": "gauge", "z_mm": Z.round(1), "nozzle_c": UM[:, 0].round(0),
                    "fan_pct": UM[:, 1].round(0), "flow": 1.10, "speed_pct": 100.0, "T_pred_c": TM.round(1)})
pd.concat([pre, pms]).to_csv(HERE / "schedule_push_mpc.csv", index=False)

# predicted realised profiles (bias-corrected waist; necks shown raw + realised neck bias of same family)
prof = pd.DataFrame({"z_mm": Z, "baseline": Tb, "bc110": Tc, "mpc110": Tm, "pc110": TP, "pm110": TM})
prof.round(1).to_csv(HERE / "predicted_profiles.csv", index=False)
pz = {}
for name, T, fam in (("baseline", Tb, "baseline"), ("bc110", Tc, "best_constant"), ("mpc110", Tm, "mpc"),
                     ("pc110", TP, "best_constant"), ("pm110", TM, "mpc")):
    s = summ(T)
    pz[name] = {k: round(s[k] - float(bias[fam, k]), 1) for k in s} | {"model_" + k: round(s[k], 1) for k in s}
OUT["predicted_realised_zone_T"] = pz
print(json.dumps(pz, indent=1))

# ---------------- power ----------------
sd = 0.00495; grand = 0.088
from scipy import stats
def mde(na, nb, alpha=0.05, power=0.8):
    df = na + nb - 2; t = stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)
    return t * sd * np.sqrt(1 / na + 1 / nb) / grand * 100
pw = [dict(contrast=c, n_a=a, n_b=b, mde_pct=round(mde(a, b), 1)) for c, a, b in [
    ("pm110 vs pc110 (neck heating at fan 5)", 5, 5), ("mpc110 vs bc110 (replicate)", 5, 4),
    ("neck heating main effect (pm+mpc vs pc+bc)", 10, 9), ("fan 5 vs fan 12 main effect (pc+pm vs bc+mpc)", 10, 9),
    ("neck heating, pooled with B20261206C (+6 mpc, +5 bc)", 16, 14), ("any flow-1.10 arm vs baseline", 5, 3),
    ("best new arm vs B20261206C MPC (cross-batch)", 5, 6), ("33 per arm (size the report quoted for a 3 % effect)", 33, 33)]]
pw = pd.DataFrame(pw); pw.to_csv(HERE / "power.csv", index=False); print(pw.to_string(index=False))
OUT["power"] = pw.to_dict("records")
(HERE / "diagnosis.json").write_text(json.dumps(OUT, indent=1, default=float))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
col = {"baseline": "#888", "bc110": "#457", "mpc110": "#c52", "pc110": "#2a7", "pm110": "#a3c"}
for n in col: ax[0].plot(Z, prof[n], color=col[n], label=n, lw=2)
ax[0].axvspan(Z.min(), 21.4, color="k", alpha=.06); ax[0].axvspan(41.8, Z.max(), color="k", alpha=.06)
ax[0].set_xlabel("z (mm), shaded = necks"); ax[0].set_ylabel("ARX predicted T (°C, uncorrected)"); ax[0].legend(fontsize=8)
ax[0].set_title("Predicted gauge profiles (waist reads ~%.0f/%.0f C high for const/MPC)" % (B_CONST, B_MPC), fontsize=9)
for n, s in (("mpc110", pd.read_csv(MPC / "schedule_mpc_nozzle_fan.csv")), ("pm110", pd.concat([pre, pms])), ("pc110", pcs)):
    ax[1].plot(s.layer * 0.2, s.nozzle_c, color=col[n], label=f"{n} nozzle"); ax[1].plot(s.layer * 0.2, 200 + 4 * s.fan_pct, color=col[n], ls="--", label=f"{n} fan x4+200")
ax[1].axhline(256, color=col["bc110"], lw=.8, label="bc110 nozzle 256"); ax[1].set_xlabel("z (mm)"); ax[1].legend(fontsize=7); ax[1].set_title("Schedules")
for a, g in claude.groupby("arm"): ax[2].scatter(g.T_waist, g.peak_load, label=f"B20261206C {a}")
ax[2].set_xlabel("realised waist IR (°C)"); ax[2].set_ylabel("peak load (relative)"); ax[2].legend(fontsize=7); ax[2].set_title("Last batch (Claude arms)")
fig.tight_layout(); fig.savefig(HERE / "design_overview.png", dpi=130)
