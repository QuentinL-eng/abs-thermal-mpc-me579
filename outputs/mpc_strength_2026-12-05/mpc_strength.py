#!/usr/bin/env python3
"""Layer-varying (mid-print) MPC for stronger bend-test coupons, built on the piece-1 thermal ARX.

What the data can and cannot say
  * 46 bend-test coupons, each printed at ONE constant setting (19 conditions). Strength is known per coupon,
    temperature per 2-layer step. A coupon-level surrogate in settings space is therefore valid for
    constant-setting policies.  -> used to choose the best constant setting.
  * Which layer governs strength (per-layer law) is NOT identifiable from constant prints: the necks
    (gauge ends) always run ~55-60 C colder than the waist. The MPC benefit is predicted under the
    explicit hypothesis H1 "the coldest neck governs" (the coupons crack at the necks), with H0 = no gain.

Plant      T[k+1] = a T[k] + (1-a) theta . x(nozzle, fan, flow, bed, layer_time, z)     (piece-1 ARX)
MPC        min sum (T - T_ref)^2 + move cost, horizon 10 steps (20 layers), rate + range limits,
           offset-free (integral disturbance estimate from the IR camera each step).

    python3 mpc_strength.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
P1 = HERE.parent / "piece1_thermal_predictor"
RNG = np.random.default_rng(579)

# ---------------- plant ----------------
M = json.loads((P1 / "thermal_predictor_model.json").read_text())
A = M["pole_a"]; TH = M["theta_equilibrium"]; BED = 110.0
ZC = json.loads((HERE / "arx_z_correction.json").read_text())   # neck-bias fix (check_arx_z.py, LOSO-checked)
fr = pd.read_csv(P1 / "thermal_frames_dataset.csv"); fr = fr[fr.is_settled & (fr.bed_setpoint_c == BED)]
LAYERS = np.arange(93, 224, 2); Z = LAYERS * 0.2; K = len(LAYERS)
lt_l = fr.groupby("layer").layer_time_s.median()
LT0 = np.interp(LAYERS, lt_l.index, lt_l.values)          # nominal layer time at 100 % speed (geometry)
NECK = (Z <= 21.4) | (Z >= 41.8); WAIST = (Z >= 28) & (Z <= 35)


def t_eq(u, k):
    noz, fan, flow, spd = u
    lt = float(np.clip(LT0[k] * 100.0 / spd, 0.5, 15.0)); zn = (Z[k] - 31.6) / 13.0; fs = (fan - 10) / 5
    return (TH["intercept"] + TH["noz_10c"] * (noz - 260) / 10 + TH["fan_5pct"] * fs + TH["fan_5pct_sq"] * fs ** 2
            + TH["flow_005"] * (flow - 1) / 0.05 + TH["bed_10c"] * (BED - 100) / 10 + TH["inv_lt"] * (1 / lt - 1 / 3)
            + TH["lt_s"] * (lt - 3) + TH["z_norm"] * zn + TH["z_norm_sq"] * zn ** 2
            + ZC["zn3"] * zn ** 3 + ZC["zn4"] * zn ** 4)


BASE = np.array([260.0, 10.0, 1.00, 100.0])


def step(T, u, k, gain=1.0, bias=0.0, noise=0.0):
    ref = t_eq(BASE, k)
    return A * T + (1 - A) * (ref + gain * (t_eq(u, k) - ref) + bias) + noise


def rollout(T0, U, k0, noise=None, **kw):
    out, T = [], T0
    for i, u in enumerate(U):
        T = step(T, u, k0 + i, noise=0.0 if noise is None else noise[i], **kw); out.append(T)
    return np.array(out)


# ---------------- data / surrogates ----------------
D = pd.read_csv(HERE / "strength_thermal_dataset.csv")
CONDS = D.condition.unique()


def boot(fn, n=500):
    return np.array([fn(pd.concat([D[D.condition == c] for c in RNG.choice(CONDS, len(CONDS))])) for _ in range(n)])


def fit_waist(df):        # coupon-level: S ~ waist T (quadratic) + flow   (valid for constant settings)
    tn = (df.T_settled_waist_mean_c - 200) / 20; fn = (df.flow - 1) / 0.05
    return np.linalg.lstsq(np.column_stack([np.ones(len(df)), tn, tn ** 2, fn]), df.Bend_Index, rcond=None)[0]


def s_waist(Tw, flow, b):
    tn = (Tw - 200) / 20; return b[0] + b[1] * tn + b[2] * tn ** 2 + b[3] * (flow - 1) / 0.05


def fit_neck(df):         # H1 slope: S ~ coldest-neck T + flow, coupons whose waist is not overheated
    df = df[df.T_settled_waist_mean_c <= 210]
    return np.linalg.lstsq(np.column_stack([np.ones(len(df)), df.T_end, (df.flow - 1) / 0.05]), df.Bend_Index, rcond=None)[0]


BW = fit_waist(D); BW_BOOT = boot(fit_waist)
BN = fit_neck(D); BN_BOOT = boot(fit_neck)

# ---------------- limits ----------------
LO = np.array([230.0, 5.0, 0.90, 100.0]); HI = np.array([280.0, 20.0, 1.10, 100.0])   # speed fixed unless variant
RATE = np.array([4.0, 5.0, 0.02, 10.0])                     # per 2-layer step (~5-8 s)
SCALE = np.array([10.0, 5.0, 0.05, 10.0])


def best_constant():
    """Grid over constant settings, scored with the coupon-level surrogate on predicted waist T."""
    best = None
    for noz in np.arange(230, 281, 2.0):
        for fan in np.arange(5, 21, 1.0):
            for flow in (1.00, 1.05, 1.10):
                u = np.array([noz, fan, flow, 100.0])
                T = rollout(t_eq(u, 0), np.tile(u, (K, 1)), 0)
                sc = s_waist(T[WAIST].mean(), flow, BW) - 1e-3 * np.sum(((u - BASE) / SCALE) ** 2)
                if best is None or sc > best[0]: best = (sc, u)
    return best[1]


# ---------------- MPC ----------------
N_H = 10; W_MOVE = 2.0; W_REG = 1.0
U_HOME = BASE.copy()   # set to the best-constant setting in main(); MPC leans back toward it


def mpc_step(T_meas, u_prev, k, d_hat, T_ref, lo, hi, free):
    n = min(N_H, K - k); nf = len(free)

    def unpack(x):
        U = np.tile(u_prev, (n, 1)).astype(float)
        U[:, free] = np.clip(u_prev[free] + np.cumsum(x.reshape(n, nf) * RATE[free], axis=0), lo[free], hi[free])
        return U

    def cost(x):
        U = unpack(x); T = rollout(T_meas, U, k, bias=d_hat)
        return (np.sum((T - T_ref[k:k + n]) ** 2) + W_MOVE * np.sum(x ** 2) * 10
                + W_REG * np.sum(((U - U_HOME) / SCALE) ** 2))

    r = minimize(cost, np.zeros(n * nf), method="L-BFGS-B", bounds=[(-1, 1)] * (n * nf), options={"maxiter": 150})
    return unpack(r.x)[0]


PRE_STEPS = 10   # 20 layers before the gauge are printed at a preconditioning setting


def precondition(T_ref, lo, hi, free, u_home):
    """Setting for the pre-gauge layers: steady state at the gauge start closest to T_ref[0]."""
    best = None
    grids = [np.arange(lo[j], hi[j] + 1e-9, {0: 1.0, 1: 1.0, 2: 0.01, 3: 5.0}[j]) if j in free else [u_home[j]] for j in range(4)]
    for noz in grids[0]:
        for fan in grids[1]:
            for spd in grids[3]:
                u = np.array([noz, fan, u_home[2], spd])
                c = (t_eq(u, 0) - T_ref[0]) ** 2 + W_REG * np.sum(((u - u_home) / SCALE) ** 2)
                if best is None or c < best[0]: best = (c, u)
    return best[1]


def run_mpc(u0, T_ref, lo, hi, free, gain=1.0, bias=0.0, noise=None, cam_sd=2.0):
    noise = np.zeros(K) if noise is None else noise
    u = u0.copy(); ref0 = t_eq(BASE, 0)
    T_true = ref0 + gain * (t_eq(u, 0) - ref0) + bias; T_meas = T_true; d_hat = 0.0; Ts, Us = [], []
    for k in range(K):
        u = mpc_step(T_meas, u, k, d_hat, T_ref, lo, hi, free)
        T_pred = step(T_meas, u, k, bias=d_hat)
        T_true = step(T_true, u, k, gain=gain, bias=bias, noise=noise[k])
        T_meas = T_true + (RNG.normal(0, cam_sd) if cam_sd else 0.0)
        d_hat += 0.15 * (T_meas - T_pred) / (1 - A)
        Ts.append(T_true); Us.append(u.copy())
    return np.array(Ts), np.array(Us)


def run_const(u, gain=1.0, bias=0.0, noise=None):
    ref0 = t_eq(BASE, 0)
    return rollout(ref0 + gain * (t_eq(u, 0) - ref0) + bias, np.tile(u, (K, 1)), 0, gain=gain, bias=bias,
                   noise=np.zeros(K) if noise is None else noise), np.tile(u, (K, 1))


def neck_T(T):  # coldest neck mean (same definition as T_end in the dataset)
    return min(T[Z <= 21.4].mean(), T[Z >= 41.8].mean())


def main():
    global U_HOME
    uC = best_constant(); U_HOME = uC.copy()
    Tc, _ = run_const(uC)
    T_ref = np.full(K, Tc[WAIST].mean())                        # flat profile at best-constant waist level
    variants = {
        "mpc_nozzle_fan": (np.r_[LO[:3], 100.0], np.r_[HI[:3], 100.0], [0, 1]),
        "mpc_nozzle_fan_speed": (np.r_[LO[:3], 100.0], np.r_[HI[:3], 150.0], [0, 1, 3]),
    }
    print(f"best constant: nozzle {uC[0]:.0f} C, fan {uC[1]:.0f} %, flow {uC[2]:.2f};  T_ref {T_ref[0]:.1f} C")

    # nominal trajectories + schedules
    Tb, Ub = run_const(BASE)
    nominal = {"baseline": (Tb, Ub), "best_constant": (Tc, np.tile(uC, (K, 1)))}
    U_PRE = {}
    for name, (lo, hi, free) in variants.items():
        U_PRE[name] = precondition(T_ref, lo, hi, free, uC)
        print(f"{name}: precondition {np.round(U_PRE[name], 2)}")
        nominal[name] = run_mpc(U_PRE[name], T_ref, lo, hi, free, cam_sd=0)
    for name in variants:
        T, U = nominal[name]
        pre = pd.DataFrame({"layer": LAYERS[0] - 2 * np.arange(PRE_STEPS, 0, -1), "phase": "pre"})
        for c, j, r in (("nozzle_c", 0, 0), ("fan_pct", 1, 0), ("flow", 2, 2), ("speed_pct", 3, 0)):
            pre[c] = round(U_PRE[name][j], r)
        sch = pd.DataFrame({"layer": LAYERS, "phase": "gauge", "z_mm": Z.round(1), "nozzle_c": U[:, 0].round(0), "fan_pct": U[:, 1].round(0),
                      "flow": U[:, 2].round(2), "speed_pct": U[:, 3].round(0), "T_pred_c": T.round(1),
                      "T_baseline_c": Tb.round(1), "T_bestconst_c": Tc.round(1)})
        pd.concat([pre, sch]).to_csv(HERE / f"schedule_{name}.csv", index=False)
    cst = pd.DataFrame({"layer": np.r_[LAYERS[0] - 2 * np.arange(PRE_STEPS, 0, -1), LAYERS],
                        "phase": ["pre"] * PRE_STEPS + ["gauge"] * K, "nozzle_c": uC[0], "fan_pct": uC[1],
                        "flow": uC[2], "speed_pct": 100.0, "T_pred_c": np.r_[[np.nan] * PRE_STEPS, Tc.round(1)]})
    cst.to_csv(HERE / "schedule_best_constant.csv", index=False)

    # Monte Carlo (identical disturbances per draw): gain +-20 %, coupon offset 4.2 C, process noise 1.5 C
    rows = []
    for i in range(30):
        g = RNG.uniform(0.8, 1.2); b = RNG.normal(0, 4.2); nz = RNG.normal(0, 1.5, K)
        runs = {"baseline": run_const(BASE, g, b, nz), "best_constant": run_const(uC, g, b, nz)}
        for name, (lo, hi, free) in variants.items():
            runs[name] = run_mpc(U_PRE[name], T_ref, lo, hi, free, g, b, nz)
        for name, (T, U) in runs.items():
            rows.append(dict(mc=i, policy=name, T_neck=neck_T(T), T_waist=T[WAIST].mean(), T_max=T.max(),
                             T_range=T.max() - T.min(), flow=U[:, 2].mean()))
    mc = pd.DataFrame(rows); mc.to_csv(HERE / "mpc_montecarlo.csv", index=False)

    # strength predictions
    summ = {"best_constant_setting": dict(zip(["nozzle_c", "fan_pct", "flow"], uC[:3])), "T_ref_c": T_ref[0],
            "surrogate_waist_beta": BW.tolist(), "surrogate_neck_beta_H1": BN.tolist(),
            "n_coupons": len(D), "n_conditions": len(CONDS), "policies": {}}
    tb = mc[mc.policy == "baseline"].set_index("mc")
    S_base = s_waist(tb.T_waist.values[:, None], 1.0, BW_BOOT.T)            # (mc, boot)
    for p in mc.policy.unique():
        m = mc[mc.policy == p].set_index("mc")
        if p in ("baseline", "best_constant"):
            S = s_waist(m.T_waist.values[:, None], m.flow.values[:, None], BW_BOOT.T)
        else:  # H1: best-constant prediction + neck-temperature gain over best constant
            mcC = mc[mc.policy == "best_constant"].set_index("mc")
            S = (s_waist(mcC.T_waist.values[:, None], mcC.flow.values[:, None], BW_BOOT.T)
                 + BN_BOOT[:, 1][None, :] * (m.T_neck.values - mcC.T_neck.values)[:, None])
        pct = 100 * (S / S_base - 1)
        summ["policies"][p] = dict(
            T_neck_c=m.T_neck.mean(), T_waist_c=m.T_waist.mean(), T_max_c=m.T_max.mean(), T_range_c=m.T_range.mean(),
            T_neck_sd_c=m.T_neck.std(),
            strength_pct_vs_baseline_median=float(np.median(pct)),
            strength_pct_vs_baseline_90CI=[float(np.percentile(pct, 5)), float(np.percentile(pct, 95))])
    (HERE / "mpc_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    plots(nominal, Tb)


def plots(nominal, Tb):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"baseline": "#888", "best_constant": "#457", "mpc_nozzle_fan": "#c52", "mpc_nozzle_fan_speed": "#2a7"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    tn = D.T_end; ax[0].scatter(D.T_end, D.Bend_Index, c=D.flow, cmap="viridis", s=20)
    ax[0].set_xlabel("coldest-neck IR temperature (°C)"); ax[0].set_ylabel("bend-test Bend_Index")
    ax[0].set_title("Strength vs neck temperature (colour = flow)")
    for n, (T, U) in nominal.items():
        ax[1].plot(Z, T, color=col[n], lw=2.2 if "mpc" in n else 1.4, label=n)
    ax[1].axvspan(Z.min(), 21.4, color="k", alpha=.06); ax[1].axvspan(41.8, Z.max(), color="k", alpha=.06)
    ax[1].set_xlabel("z (mm)  — shaded = necks"); ax[1].set_ylabel("predicted T (°C)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Gauge temperature profile (ARX)")
    for n in ("mpc_nozzle_fan", "mpc_nozzle_fan_speed"):
        U = nominal[n][1]; ax[2].plot(Z, U[:, 0], color=col[n], label=f"{n}: nozzle °C")
        ax[2].plot(Z, 200 + 4 * U[:, 1], color=col[n], ls="--", label=f"{n}: fan % (×4 +200)")
    U = nominal["mpc_nozzle_fan_speed"][1]; ax[2].plot(Z, U[:, 3] + 130, color="#2a7", ls=":", label="speed % (+130)")
    ax[2].set_xlabel("z (mm)"); ax[2].set_title("MPC layer schedule"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(HERE / "mpc_overview.png", dpi=150)


if __name__ == "__main__":
    main()
