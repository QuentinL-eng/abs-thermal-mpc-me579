"""Does playing the nominal MPC schedule open-loop (baked into G-code) hold up under the same disturbances?"""
import numpy as np, pandas as pd, json
import mpc_strength as m
rng = np.random.default_rng(7)
s = pd.read_csv("schedule_mpc_nozzle_fan.csv"); g = s[s.phase == "gauge"]
U = g[["nozzle_c", "fan_pct", "flow", "speed_pct"]].to_numpy(float)
u_pre = s[s.phase == "pre"].iloc[0][["nozzle_c", "fan_pct", "flow", "speed_pct"]].to_numpy(float)
uC = np.array([256, 12, 1.10, 100.0])
rows = []
for i in range(300):
    gain = rng.uniform(0.8, 1.2); b = rng.normal(0, 4.2); nz = rng.normal(0, 1.5, m.K)
    ref0 = m.t_eq(m.BASE, 0)
    T0 = ref0 + gain * (m.t_eq(u_pre, 0) - ref0) + b
    To = m.rollout(T0, U, 0, gain=gain, bias=b, noise=nz)
    Tc, _ = m.run_const(uC, gain, b, nz)
    rows.append(dict(neck_ol=m.neck_T(To), waist_ol=To[m.WAIST].mean(), tmax_ol=To.max(),
                     neck_c=m.neck_T(Tc), waist_c=Tc[m.WAIST].mean()))
d = pd.DataFrame(rows); d["neck_gain"] = d.neck_ol - d.neck_c
print(d.describe().loc[["mean", "std", "min", "max"]].round(1).to_string())
cl = json.load(open("mpc_summary.json"))["policies"]["mpc_nozzle_fan"]
print(f"closed-loop (30 MC): neck {cl['T_neck_c']:.1f}  waist {cl['T_waist_c']:.1f}  Tmax {cl['T_max_c']:.1f}")
print("P(open-loop neck gain over best-constant >= 15 C):", (d.neck_gain >= 15).mean())
