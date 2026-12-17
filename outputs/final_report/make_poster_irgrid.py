#!/usr/bin/env python3
"""IR frame grid + side-view temperature map for the final deck (round 1, Claude coupons).

    python3 -I make_ir_grid.py

(a) Mean settled IR frame per setting (rows) at the lower neck, waist and upper neck (columns),
    labelled with the mean top-9-pixel ROI temperature, i.e. the value the thermal tracker reports.
(b) Type V gauge outline seen from the side, each layer coloured by its temperature:
    measured by the camera, and predicted by the thermal model (schedule CSV T_pred columns).
Writes figs_white/ir_grid.png.
"""
import site
import sys
from pathlib import Path

sys.path.append(site.getusersitepackages())
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MPC = ROOT / "outputs/mpc_strength_2026-12-05"
sys.path.insert(0, str(ROOT / "Reinforcement_Learning_Overhang/specimen_farm/thermal_predictor"))
from extract_thermal_dataset import extract_specimen, FRAME_SHAPE, SETTLED_DT_MS  # noqa: E402

import json  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

CAP = MPC / "competition/thermal_captures"
SCHED = pd.read_csv(MPC / "competition/print_schedule.csv")
ARMS = [("baseline", "Default"), ("best_constant", "Fixed setting"), ("mpc", "MPC")]
BANDS = [("lower neck", 93, 107), ("waist", 141, 175), ("upper neck", 209, 223)]  # layers; tracker's z bands
HALF = 12  # crop half-size, px
CMAP = "inferno"
NORM = Normalize(60, 200)
INK, MUTED = "#4A4A4A", "#7A7A7A"

for f in Path("/Library/Fonts").glob("Arial*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 24, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#BFBFBF"})


def coupon_frames(sid, slot):
    d = CAP / sid
    df = extract_specimen(d, dict(specimen_id=sid, planned_condition="x 260C fan 10% flow 1.00", bed_c=110,
                                  slot_center_xy_mm=slot))
    if df is None:
        return None, None
    rc, cc = int(df.roi_center_r.iloc[0]), int(df.roi_center_c.iloc[0])
    frames = {}
    for j in sorted(d.glob("layer_*_frame_*.json")):
        m = json.loads(j.read_text())
        dt = (m["frame_received_monotonic_ns"] - m["capture_started_monotonic_ns"]) / 1e6
        if dt < SETTLED_DT_MS:
            continue
        im = np.fromfile(j.with_suffix(".f32"), dtype="<f4").reshape(FRAME_SHAPE)
        pad = np.pad(im, HALF, mode="edge")
        frames[int(m["layer"])] = pad[rc:rc + 2 * HALF + 1, cc:cc + 2 * HALF + 1]
    return frames, df[df.is_settled]


data = {}
for arm, _ in ARMS:
    rows = SCHED[(SCHED.model == "Claude") & (SCHED.arm == arm)]
    crops = {b: [] for b, _, _ in BANDS}
    vals = {b: [] for b, _, _ in BANDS}
    prof = []
    for r in rows.itertuples():
        fr, df = coupon_frames(r.specimen_id, [r.slot_x, r.slot_y])
        if fr is None:
            continue
        for b, lo, hi in BANDS:
            sel = [fr[k] for k in fr if lo <= k <= hi]
            if sel:
                crops[b].append(np.mean(sel, axis=0))
            v = df[(df.layer >= lo) & (df.layer <= hi)].T_top9_roi
            if len(v):
                vals[b].append(v.mean())
        prof.append(df.set_index("layer").T_top9_roi)
    p = pd.concat(prof, axis=1).mean(axis=1).sort_index()
    data[arm] = dict(n=len(prof), crops={b: np.mean(c, axis=0) for b, c in crops.items()},
                     vals={b: float(np.mean(v)) for b, v in vals.items()}, profile=p)

# model predictions per layer (gauge layers only)
s = pd.read_csv(MPC / "schedule_mpc_nozzle_fan.csv").dropna(subset=["T_pred_c"]).set_index("layer")
pred = {"mpc": s.T_pred_c, "best_constant": s.T_bestconst_c, "baseline": s.T_baseline_c}


def half_width(z):
    """ASTM D638 Type V outline (mm): W 3.18, WO 9.53, R 12.7, narrow 27.0-36.5 mm, fillets to 18.6 / 44.9 mm."""
    R, w, wo = 12.7, 3.18 / 2, 9.53 / 2
    if 27.0 <= z <= 36.5:
        return w
    dz = 27.0 - z if z < 27.0 else z - 36.5
    if dz >= 8.4:
        return wo
    return w + R - np.sqrt(max(R ** 2 - dz ** 2, 0))


def side_view(ax, series, title):
    s = series.sort_index()
    layers = np.arange(93, 224)
    t = np.interp(layers, s.index.values, pd.Series(s.values).rolling(3, center=True, min_periods=1).mean().values)
    polys, cols = [], []
    for L, T in zip(layers, t):
        z0, z1 = L * 0.2, (L + 1) * 0.2
        h0, h1 = half_width(z0), half_width(z1)
        polys.append([(-h0, z0), (h0, z0), (h1, z1), (-h1, z1)])
        cols.append(T)
    pc = PolyCollection(polys, array=np.array(cols), cmap=CMAP, norm=NORM, edgecolors="face", linewidths=0.4)
    ax.add_collection(pc)
    zz = np.linspace(18.6, 44.8, 200)
    hw = np.array([half_width(z) for z in zz])
    ax.plot(hw, zz, color="#BFBFBF", lw=0.8)
    ax.plot(-hw, zz, color="#BFBFBF", lw=0.8)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(18, 45.5)
    ax.set_title(title, fontsize=22, color=INK, pad=4)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)


fig = plt.figure(figsize=(13.2, 7.6), dpi=170)
gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=0.2, left=0.06, right=0.9, top=0.86, bottom=0.05)
ga = gs[0].subgridspec(3, 3, hspace=0.32, wspace=0.08)
for i, (arm, label) in enumerate(ARMS):
    for j, (band, _, _) in enumerate(BANDS):
        ax = fig.add_subplot(ga[i, j])
        ax.imshow(data[arm]["crops"][band], cmap=CMAP, norm=NORM, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.97, 0.04, f"{data[arm]['vals'][band]:.0f} °C", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=22, color="white", fontweight="bold")
        if i == 0:
            ax.set_title(band, fontsize=24, color=INK, pad=5)
        if j == 0:
            ax.set_ylabel(label, fontsize=24, color=INK, labelpad=6)
fig.text(0.06, 0.955, "(a) IR camera, mean frame", fontsize=26, fontweight="bold", color=INK)

gb = gs[1].subgridspec(1, 4, wspace=0.25)
panels = [("best_constant", "measured", "Fixed\ncamera"), ("best_constant", "model", "Fixed\nmodel"),
          ("mpc", "measured", "MPC\ncamera"), ("mpc", "model", "MPC\nmodel")]
for k, (arm, kind, title) in enumerate(panels):
    ax = fig.add_subplot(gb[0, k])
    side_view(ax, data[arm]["profile"] if kind == "measured" else pred[arm], title)
    if k == 0:
        ax.set_ylabel("Height up the coupon (mm)", fontsize=22)
    else:
        ax.set_yticklabels([])
fig.text(0.56, 0.955, "(b) Side view: camera vs. model", fontsize=26, fontweight="bold", color=INK)

cax = fig.add_axes([0.925, 0.12, 0.012, 0.66])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax)
cb.ax.set_title("°C", fontsize=24, color=INK, pad=8)
cb.outline.set_visible(False)

out = HERE / "figs/ir_grid_poster.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, facecolor="white")
for arm, _ in ARMS:
    print(arm, data[arm]["n"], {b: round(v, 1) for b, v in data[arm]["vals"].items()})
print("wrote", out)
