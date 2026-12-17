#!/usr/bin/env python3
"""Poster-size versions of the report figures (large type, 1:1 on the 48 x 36 in poster).

    python3 -I make_report_figs.py      # first: writes figs/numbers.json and figs/profiles.csv
    python3 -I make_poster_figs.py      # then this: writes figs/poster_*.png
    python3 -I make_poster_irgrid.py    # IR frame grid at poster type size

Three colours only (gray = Default, blue = Best fixed, crimson = MPC), as the poster template asks.
"""
import json
import site
import sys
import zipfile
from pathlib import Path

sys.path.append(site.getusersitepackages())
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGS = HERE / "figs"
sys.path.append(str(ROOT / "outputs/tensile_MPC2/analysis"))
sys.path.append(str(ROOT / "Reinforcement_Learning_Overhang/specimen_farm/thermal_predictor"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy import stats  # noqa: E402

for folder in ("/Library/Fonts", "/System/Library/Fonts/Supplemental"):
    for f in Path(folder).glob("Arial*.ttf"):
        font_manager.fontManager.addfont(str(f))

INK, MUTED, GRID = "#222222", "#555555", "#DDDDDD"
GRAY, BLUE, RED = "#8C8C8C", "#2F78B7", "#981E32"
plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 24, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.6,
                     "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.major.size": 6, "ytick.major.size": 6})
N = json.loads((FIGS / "numbers.json").read_text())
ARMS = [("baseline", "Default", GRAY), ("pc110", "Best fixed", BLUE), ("pm110", "MPC v2", RED)]
D = pd.read_csv(ROOT / "outputs/tensile_MPC2/analysis/per_coupon_results.csv")
R2 = D[D["round"] == 2]


def style(ax):
    ax.grid(axis="y", color=GRID, zorder=0, lw=1.4)


def save(fig, name):
    fig.savefig(FIGS / name, facecolor="white", bbox_inches="tight", pad_inches=0.06, dpi=170)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ pipeline
fig, ax = plt.subplots(figsize=(13.6, 3.3))
ax.set_xlim(0, 102)
ax.set_ylim(0, 24)
ax.axis("off")
boxes = [("1 Watch", "IR camera on\nthe print head", GRAY), ("2 Model", "Predicts layer\ntemperature", BLUE),
         ("3 Plan", "MPC sets\nnozzle, fan", RED), ("4 Print", "Plan runs from\nthe G-code", GRAY),
         ("5 Test", "Bend test:\nload, energy", BLUE)]
w, gap = 17.0, 4.25
for i, (h, t, c) in enumerate(boxes):
    x = i * (w + gap) + 0.5
    ax.add_patch(FancyBboxPatch((x, 0.5), w, 23, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=c, lw=3))
    ax.add_patch(FancyBboxPatch((x, 15.5), w, 8, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec=c, lw=3))
    ax.text(x + w / 2, 19.5, h, ha="center", va="center", color="white", fontsize=25, fontweight="bold")
    ax.text(x + w / 2, 8, t, ha="center", va="center", color=INK, fontsize=18.5, linespacing=1.3)
    if i < len(boxes) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.5, 12), (x + w + gap - 0.5, 12), arrowstyle="-|>", mutation_scale=30,
                                     color=MUTED, lw=3))
save(fig, "poster_method.png")

# ------------------------------------------------------------------ thermal model
cv = N["cv"]
P = pd.read_csv(FIGS / "profiles.csv")
fig, ax = plt.subplots(figsize=(8.6, 5.2))
names = ["No\nchange", "Trees", "Ridge", "ARX\n(ours)"]
vals = [cv["persistence_rollout"], cv["gb_rollout"], cv["ridge_rollout"], cv["arx_rollout"]]
ax.bar(range(4), vals, color=[GRAY, GRAY, GRAY, RED], width=0.66, zorder=2)
for i, v in enumerate(vals):
    ax.text(i, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=28, fontweight="bold")
ax.set_xticks(range(4), names, fontsize=23)
ax.set_ylabel("Error, whole coupon (°C)")
ax.set_ylim(0, 45)
style(ax)
save(fig, "poster_model.png")

# ------------------------------------------------------------------ bend-test results
fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw=dict(wspace=0.2))
rng = np.random.default_rng(3)
for ax, col, ttl in [(axs[0], "peak", "Peak load"), (axs[1], "E_break", "Energy to break")]:
    ref = R2[R2.arm == "baseline"][col].mean()
    for i, (arm, label, colr) in enumerate(ARMS):
        v = 100 * R2[R2.arm == arm][col].to_numpy() / ref
        m = v.mean()
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.bar(i, m, width=0.64, color=colr, zorder=2)
        ax.errorbar(i, m, yerr=half, color=INK, capsize=9, lw=3, capthick=3, zorder=4)
        ax.scatter(i + rng.uniform(-0.17, 0.17, v.size), v, s=70, color="white", ec=INK, lw=1.6, zorder=5)
        ax.text(i, 5, f"{m:.0f}", ha="center", va="bottom", fontsize=32, fontweight="bold",
                color=INK if colr == GRAY else "white", zorder=6)
    ax.set_xticks(range(3), [a[1] for a in ARMS], fontsize=23)
    ax.set_title(f"{ttl} (Default = 100)", loc="left", fontsize=26, fontweight="bold")
    ax.set_ylim(0, 215 if col == "E_break" else 150)
    style(ax)
save(fig, "poster_results.png")

# ------------------------------------------------------------------ load vs pull distance
ref = R2[R2.arm == "baseline"].peak.mean()
fig, ax = plt.subplots(figsize=(12.4, 5.4))
CUR = pd.read_csv(FIGS / "load_curves_relative.csv")   # per-coupon relative load vs pull distance (Default peak = 100)
for arm, label, colr in ARMS:
    for i, (n, d) in enumerate(CUR[CUR.arm == arm].groupby("coupon", sort=False)):
        ax.plot(d.pull_mm, d.load_rel_default_peak_100, color=colr, lw=3 if arm != "baseline" else 2.2,
                    alpha=0.9 if arm != "baseline" else 0.6, label=label if i == 0 else None, zorder=3 if arm == "pm110" else 2)
ax.set_xlim(1.5, 6)
ax.set_ylim(0, 150)
ax.set_xlabel("Pull distance (mm)")
ax.set_ylabel("Load (Default peak = 100)")
ax.legend(frameon=False, fontsize=23, loc="upper left", handlelength=1.8)
style(ax)
ax.grid(axis="x", color=GRID, zorder=0, lw=1.4)
save(fig, "poster_curves.png")

# ------------------------------------------------------------------ how confident: contrasts with 95% CI
rows = [("Peak load", "Best fixed vs. Default", "peak:pc110_vs_baseline", BLUE),
        ("Peak load", "MPC v2 vs. Best fixed", "peak:pm110_vs_pc110", RED),
        ("Energy to break", "Best fixed vs. Default", "E_break:pc110_vs_baseline", BLUE),
        ("Energy to break", "MPC v2 vs. Best fixed", "E_break:pm110_vs_pc110", RED)]
fig, ax = plt.subplots(figsize=(13.6, 4.7))
ys = [3.6, 2.6, 1.0, 0.0]
for (grp, lab, key, colr), y in zip(rows, ys):
    v = N[key]
    ax.errorbar(v["pct"], y, xerr=[[v["pct"] - v["lo"]], [v["hi"] - v["pct"]]], fmt="o", color=colr, ms=16, lw=5,
                capsize=10, capthick=5)
    ax.text(v["hi"] + 4, y, f"{v['pct']:+.0f}%  ({v['lo']:+.0f} to {v['hi']:+.0f})".replace("-", "−"), va="center",
            fontsize=23, fontweight="bold", color=INK)
ax.axvline(0, color=INK, lw=2.2)
ax.set_yticks(ys, [r[1] for r in rows], fontsize=22)
ax.set_ylim(-0.7, 4.3)
ax.set_xlim(-40, 140)
ax.set_xlabel("Difference in the mean, % (95% confidence interval)")
ax.text(-38, 4.05, "Peak load", fontsize=24, fontweight="bold", color=MUTED, va="center")
ax.text(-38, 1.45, "Energy to break", fontsize=24, fontweight="bold", color=MUTED, va="center")
ax.grid(axis="x", color=GRID, zorder=0, lw=1.4)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "poster_confidence.png")
