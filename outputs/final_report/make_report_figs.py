#!/usr/bin/env python3
"""Figures and numbers for the ME579 final report and poster.

    python3 -I make_report_figs.py

Reads (nothing is modified):
  outputs/piece1_thermal_predictor/cv_metrics.csv        leave-one-coupon-out model comparison (66 training coupons)
  outputs/tensile_MPC2/analysis/per_coupon_results.csv   bend-test metrics, both validation rounds
  outputs/tensile_MPC2/analysis/estimated_units.csv      estimated N / mJ per coupon
  outputs/mpc_strength_2026-12-05/next_batch/*           round-2 schedules, model predictions, IR captures (batch D, E)
Writes figs/*.png and figs/numbers.json (every number quoted in the report comes from here or from the CSVs above).

Palette: three colours only (gray = Default, blue = Best fixed, crimson = MPC), as the poster template asks.
"""
import json
import site
import sys
from pathlib import Path

sys.path.append(site.getusersitepackages())
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
sys.path.append(str(ROOT / "outputs/tensile_MPC2/analysis"))
sys.path.append(str(ROOT / "Reinforcement_Learning_Overhang/specimen_farm/thermal_predictor"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
from scipy import stats  # noqa: E402
from extract_thermal_dataset import extract_specimen  # noqa: E402

for f in Path("/Library/Fonts").glob("Arial*.ttf"):
    font_manager.fontManager.addfont(str(f))
for f in Path("/System/Library/Fonts/Supplemental").glob("Arial*.ttf"):
    font_manager.fontManager.addfont(str(f))

INK, MUTED, GRID = "#333333", "#6B6B6B", "#E4E4E4"
GRAY, BLUE, RED = "#8C8C8C", "#2F78B7", "#981E32"
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#BFBFBF",
                     "axes.spines.top": False, "axes.spines.right": False})

MPC = ROOT / "outputs/mpc_strength_2026-12-05"
NUM = {}


def style(ax):
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.tick_params(length=3)


# ---------------------------------------------------------------- statistics (Welch, as in tensile_MPC2/analysis)
def welch_pct(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = se ** 4 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return dict(pct=100 * diff / b.mean(), lo=100 * (diff - t * se) / b.mean(), hi=100 * (diff + t * se) / b.mean(), p=p,
                n_a=len(a), n_b=len(b))


D = pd.read_csv(ROOT / "outputs/tensile_MPC2/analysis/per_coupon_results.csv")
E = pd.read_csv(ROOT / "outputs/tensile_MPC2/analysis/estimated_units.csv")
R2 = D[D["round"] == 2]
E2 = E[E["round"] == 2]
ARMS = [("baseline", "Default", GRAY), ("pc110", "Best fixed", BLUE), ("pm110", "MPC v2", RED)]
for col in ["peak", "E_break", "E_full", "d80"]:
    for a, b in [("pc110", "baseline"), ("pm110", "pc110"), ("pm110", "baseline")]:
        NUM[f"{col}:{a}_vs_{b}"] = welch_pct(R2[R2.arm == a][col], R2[R2.arm == b][col])
fz = R2[R2.arm.isin(["pm110", "fz_opt", "fz_asym"])]
NUM["peak:allMPC_vs_pc110"] = welch_pct(fz.peak, R2[R2.arm == "pc110"].peak)
NUM["E_break:allMPC_vs_pc110"] = welch_pct(fz.E_break, R2[R2.arm == "pc110"].E_break)
for arm in R2.arm.unique():
    s = R2[R2.arm == arm]
    NUM[f"arm:{arm}"] = dict(n=len(s), peak=s.peak.mean(), peak_cv=100 * s.peak.std(ddof=1) / s.peak.mean(),
                             E_break=s.E_break.mean(), d80=s.d80.mean())
for arm in E2.arm.unique():
    s = E2[E2.arm == arm]
    NUM[f"est:{arm}"] = dict(peak_N=s.peak_N.mean(), energy_mJ=1000 * s.energy_J.mean())

# ---------------------------------------------------------------- Fig 1: method schematic
fig, ax = plt.subplots(figsize=(10.2, 2.35), dpi=220)
ax.set_xlim(0, 102)
ax.set_ylim(0, 23)
ax.axis("off")
boxes = [("1  Watch", "IR camera on the\nprint head sees\nevery layer", GRAY),
         ("2  Model", "Thermal model\npredicts the next\nlayer's temperature", BLUE),
         ("3  Plan", "MPC sets nozzle\nand fan per layer,\ntarget 202 °C", RED),
         ("4  Print", "Plan is written\ninto the G-code;\nprints run open loop", GRAY),
         ("5  Test", "Bend test to\nfailure: peak load\nand energy to break", BLUE)]
w, gap = 16.6, 4.2
for i, (h, t, c) in enumerate(boxes):
    x = i * (w + gap) + 1
    ax.add_patch(FancyBboxPatch((x, 1), w, 21, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=c, lw=2))
    ax.add_patch(FancyBboxPatch((x, 15.5), w, 6.5, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec=c, lw=2))
    ax.text(x + w / 2, 18.75, h, ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(x + w / 2, 8.2, t, ha="center", va="center", color=INK, fontsize=9.6, linespacing=1.4)
    if i < len(boxes) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.4, 11.5), (x + w + gap - 0.4, 11.5), arrowstyle="-|>", mutation_scale=14,
                                     color=MUTED, lw=1.6))
fig.savefig(OUT / "fig_method.png", facecolor="white", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: thermal model, training CV and new prints
cv = pd.read_csv(ROOT / "outputs/piece1_thermal_predictor/cv_metrics.csv")
roll = cv[cv.scope == "full_gauge_rollout"].set_index("model").RMSE_C
one = cv[cv.scope == "1_step_2layers"].set_index("model")
NUM["cv"] = dict(arx_rollout=roll["State-Space ARX (MPC Linear)"], ridge_rollout=roll["Static Equilibrium (Ridge)"],
                 gb_rollout=roll["Gradient Boosting (Nonlinear)"], persistence_rollout=roll["Persistence (T[k+1]=T[k])"],
                 arx_one_step=one.loc["State-Space ARX (MPC Linear)", "RMSE_C"],
                 arx_one_step_mae=one.loc["State-Space ARX (MPC Linear)", "MAE_C"],
                 arx_one_step_r2=one.loc["State-Space ARX (MPC Linear)", "R2"],
                 persist_one_step=one.loc["Persistence (T[k+1]=T[k])", "RMSE_C"],
                 ridge_one_step=one.loc["Static Equilibrium (Ridge)", "RMSE_C"],
                 gb_one_step=one.loc["Gradient Boosting (Nonlinear)", "RMSE_C"])

# measured vs predicted along the coupon, round 2 (batches D and E)
meta = []
for folder, batch in [("next_batch", "D"), ("next_batch_E", "E")]:
    m = pd.read_csv(MPC / folder / "batch_manifest.csv")
    m["batch"], m["folder"] = batch, folder
    meta.append(m)
meta = pd.concat(meta)
meta.loc[meta.number == 246, ["cx", "cy"]] = (36, 135)
grid = np.arange(19, 44.01, 0.4)
pred = pd.read_csv(MPC / "next_batch/predicted_profiles.csv").set_index("z_mm")
prof, nprof = {}, {}
for arm, _, _ in ARMS:
    ps = []
    for r in meta[meta.arm == arm].itertuples():
        sid = f"B20261207{r.batch}_T{r.number}"
        folder = MPC / r.folder / "thermal_captures" / sid
        if not folder.is_dir():
            continue
        df = extract_specimen(folder, dict(specimen_id=sid, planned_condition="x 260C fan 10% flow 1.00", bed_c=110,
                                           slot_center_xy_mm=[r.cx, r.cy]))
        s = df[df.is_settled].sort_values("z_mm")
        if len(s) > 20:
            ps.append(np.interp(grid, s.z_mm, s.T_top9_roi, left=np.nan, right=np.nan))
    prof[arm] = np.nanmean(ps, axis=0)
    nprof[arm] = len(ps)
zin = (grid >= 19) & (grid <= 44)
errs = {}
for arm, _, _ in ARMS:
    pz = np.interp(grid, pred.index.values, pred[arm].values)
    d = (prof[arm] - pz)[zin]
    errs[arm] = dict(rmse=float(np.sqrt(np.nanmean(d ** 2))), bias=float(np.nanmean(d)), n_coupons=nprof[arm],
                     measured_min=float(np.nanmin(prof[arm][zin])), predicted_min=float(pz[zin].min()),
                     measured_waist=float(np.nanmax(prof[arm][zin])),
                     max_abs=float(np.nanmax(np.abs(d))))
NUM["profile_check"] = errs
pd.DataFrame({"z_mm": grid, **{f"meas_{k}": v for k, v in prof.items()},
              **{f"pred_{k}": np.interp(grid, pred.index.values, pred[k].values) for k in prof}}).to_csv(OUT / "profiles.csv", index=False)

fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=220)
names = ["Persistence", "Boosted\ntrees", "Static\nridge", "ARX\n(ours)"]
vals = [NUM["cv"]["persistence_rollout"], NUM["cv"]["gb_rollout"], NUM["cv"]["ridge_rollout"], NUM["cv"]["arx_rollout"]]
cols = [GRAY, GRAY, GRAY, RED]
ax.bar(range(4), vals, color=cols, width=0.62, zorder=2)
for i, v in enumerate(vals):
    ax.text(i, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
ax.set_xticks(range(4), names, fontsize=10.5)
ax.set_ylabel("Whole-coupon error, RMSE (°C)")
ax.set_ylim(0, 44)
ax.set_title("Predicting layer temperature (lower is better)", loc="left", fontsize=11, color=INK, fontweight="bold")
style(ax)
fig.savefig(OUT / "fig_model.png", facecolor="white", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

# ---------------------------------------------------------------- Fig 3: MPC v2 schedule vs best fixed (white)
s = pd.read_csv(MPC / "next_batch/schedule_push_mpc.csv")
c = pd.read_csv(MPC / "next_batch/schedule_push_constant.csv")
z = s.layer * 0.2
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5), dpi=220, gridspec_kw=dict(wspace=0.32))
for a, col, ttl in [(axs[0], "nozzle_c", "Nozzle (°C)"), (axs[1], "fan_pct", "Fan (%)")]:
    a.plot(z, s[col], color=RED, lw=2.6, label="MPC v2")
    a.plot(c.layer * 0.2, c[col], color=BLUE, lw=2.2, ls="--", label="Best fixed")
    a.set_title(ttl, loc="left", fontsize=11, color=INK, fontweight="bold")
    a.set_xlabel("Height (mm)")
    style(a)
axs[0].set_ylim(245, 285)
axs[1].set_ylim(0, 17)
axs[1].legend(frameon=False, fontsize=9.5, loc="upper right")
fig.savefig(OUT / "fig_schedule.png", facecolor="white", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
NUM["schedule"] = dict(mpc_nozzle_min=float(s.nozzle_c.min()), mpc_nozzle_max=float(s.nozzle_c.max()),
                       mpc_fan_min=float(s.fan_pct.min()), mpc_fan_max=float(s.fan_pct.max()),
                       const_nozzle=float(c.nozzle_c.iloc[0]), const_fan=float(c.fan_pct.iloc[0]),
                       first_layer=int(s.layer.min()), last_layer=int(s.layer.max()))

# ---------------------------------------------------------------- Fig 4: results (relative to Default = 100) with 95% CI
fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.1), dpi=220, gridspec_kw=dict(wspace=0.22))
rng = np.random.default_rng(3)
for ax, col, ttl in [(axs[0], "peak", "Peak load (Default = 100)"), (axs[1], "E_break", "Energy to break (Default = 100)")]:
    ref = R2[R2.arm == "baseline"][col].mean()
    for i, (arm, label, colr) in enumerate(ARMS):
        v = 100 * R2[R2.arm == arm][col].to_numpy() / ref
        m = v.mean()
        ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.bar(i, m, width=0.6, color=colr, zorder=2, alpha=0.95)
        ax.errorbar(i, m, yerr=ci, color=INK, capsize=5, lw=1.6, zorder=4)
        ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=18, color="white", ec=INK, lw=0.8, zorder=5)
        ax.text(i, 4, f"{m:.0f}", ha="center", va="bottom", fontsize=14, fontweight="bold",
                color=INK if colr == GRAY else "white", zorder=6)
        NUM.setdefault("rel", {}).setdefault(col, {})[arm] = dict(mean=m, ci=ci, n=len(v))
    ax.set_xticks(range(3), [a[1] for a in ARMS], fontsize=11.5)
    ax.set_title(ttl, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_ylim(0, 205 if col == "E_break" else 150)
    style(ax)
fig.savefig(OUT / "fig_results.png", facecolor="white", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

# ---------------------------------------------------------------- Fig 5: load vs pull distance, round 2 (Default peak = 100)
import zipfile  # noqa: E402
ref = R2[R2.arm == "baseline"].peak.mean()
fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=220)
CUR = pd.read_csv(OUT / "load_curves_relative.csv")   # per-coupon relative load vs pull distance (Default peak = 100)
for arm, label, colr in ARMS:
    for i, (n, d) in enumerate(CUR[CUR.arm == arm].groupby("coupon", sort=False)):
        ax.plot(d.pull_mm, d.load_rel_default_peak_100, color=colr, lw=1.5 if arm != "baseline" else 1.1,
                    alpha=0.9 if arm != "baseline" else 0.55, label=label if i == 0 else None, zorder=3 if arm == "pm110" else 2)
ax.set_xlim(1.5, 6)
ax.set_ylim(0, 135)
ax.set_xlabel("Pull distance (mm)")
ax.set_ylabel("Load (Default peak = 100)")
ax.legend(frameon=False, fontsize=10, loc="upper left", handlelength=1.8)
style(ax)
ax.grid(axis="x", color=GRID, zorder=0)
fig.savefig(OUT / "fig_curves.png", facecolor="white", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
print(json.dumps({k: NUM[k] for k in ["cv", "profile_check", "schedule", "rel"]}, indent=1, default=float))
for k in [k for k in NUM if ":" in k and k.split(":")[0] in ("peak", "E_break", "E_full", "d80")]:
    v = NUM[k]
    print(f"{k:34s} {v['pct']:+6.1f}%  CI {v['lo']:+6.1f} to {v['hi']:+6.1f}  p={v['p']:.3f}  n={v['n_a']}/{v['n_b']}")
