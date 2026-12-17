#!/usr/bin/env python3
"""Plot 2D PyTorch Spatio-Temporal Thermal CNN LOSO results & side-by-side 2D thermal frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("outputs/piece1_thermal_predictor"),
    )
    args = parser.parse_args()

    rep = json.loads((args.data_dir / "pytorch_cnn_loso_report.json").read_text())
    oof = np.load(args.data_dir / "pytorch_cnn_oof_predictions.npz", allow_pickle=False)
    fig_dir = args.data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Fig 5: 2D Thermal Image Next-Layer Prediction Showcase (4 held-out settled frames) ---
    dt = oof["cap_dt_next"]
    z = oof["z_next"]
    bg = oof["bg_next"]
    yt_im = oof["y_true_im"] * 100.0 + bg[:, None, None]
    yp_im = oof["y_pred_im_known"] * 100.0 + bg[:, None, None]
    snames = oof["specimen_names"]
    sidx = oof["specimen_idx"]
    layers = oof["layer_next"]

    # Pick 4 distinct held-out specimens around the waist (z ~ 30-34 mm) with settled frames
    picks = []
    for target_s in ["B20261119A_T002", "B20261119A_T011", "B20261119A_T012", "B20261119A_T018"]:
        matches = np.where(snames == target_s)[0]
        if len(matches) == 0:
            continue
        si = int(matches[0])
        cands = np.where((sidx == si) & (dt >= 150.0) & (z >= 29.0) & (z <= 35.0))[0]
        if len(cands):
            picks.append(int(cands[len(cands) // 2]))

    if picks:
        fig, axes = plt.subplots(len(picks), 3, figsize=(12.2, 3.1 * len(picks)), gridspec_kw={"wspace": 0.32, "hspace": 0.30})
        if len(picks) == 1:
            axes = axes[None, :]
        for row_i, k in enumerate(picks):
            t_true = yt_im[k]
            t_pred = yp_im[k]
            t_err = t_pred - t_true
            vmin, vmax = float(bg[k] - 2.0), float(max(t_true.max(), t_pred.max()))
            im0 = axes[row_i, 0].imshow(t_true, cmap="inferno", vmin=vmin, vmax=vmax)
            im1 = axes[row_i, 1].imshow(t_pred, cmap="inferno", vmin=vmin, vmax=vmax)
            im2 = axes[row_i, 2].imshow(t_err, cmap="coolwarm", vmin=-10.0, vmax=10.0)
            sname = str(snames[sidx[k]]).split("_")[1]
            mae_px = float(np.mean(np.abs(t_err)))
            axes[row_i, 0].set_title(f"{sname} L{layers[k]} (z={z[k]:.1f}mm)\nTrue Next Frame", fontsize=9.5)
            axes[row_i, 1].set_title(f"PyTorch CNN Pred\n(px MAE = {mae_px:.2f} °C)", fontsize=9.5)
            axes[row_i, 2].set_title("Residual\n(Pred - True, ±10 °C)", fontsize=9.5)
            for c_i in range(3):
                axes[row_i, c_i].set_xticks([])
                axes[row_i, c_i].set_yticks([])
            fig.colorbar(im0, ax=axes[row_i, :2], shrink=0.82, pad=0.02, label="°C")
            fig.colorbar(im2, ax=axes[row_i, 2], shrink=0.82, pad=0.04, label="Δ°C")
        fig.suptitle("Held-Out LOSO 2D Next-Layer Thermal Image Predictions (RTX 4070 PyTorch CNN)", y=1.01)
        fig.savefig(fig_dir / "fig05_pytorch_2d_image_predictions.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # --- Fig 6: PyTorch CNN Parity & Error CDF vs 0.5 C Target ---
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    settled = dt >= 150.0
    yt = oof["y_true_sc"][settled]
    yp = oof["y_pred_sc_known"][settled]
    e_top9 = np.abs(yp[:, 0] - yt[:, 0])
    e_hot = np.abs(yp[:, 2] - yt[:, 2])

    ax[0].scatter(yt[:, 0], yp[:, 0], s=14, alpha=0.55, color="#e8590c")
    lo, hi = yt[:, 0].min() - 5, yt[:, 0].max() + 5
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1.0)
    ax[0].set_xlabel("Measured Settled T_top9 (°C)")
    ax[0].set_ylabel("PyTorch CNN Predicted (°C)")
    ax[0].set_title(f"Peak Weld Zone (T_top9, dt>=150ms)\nLOSO MAE = {e_top9.mean():.2f} °C")

    ax[1].scatter(yt[:, 2], yp[:, 2], s=14, alpha=0.55, color="#1971c2")
    lo, hi = yt[:, 2].min() - 5, yt[:, 2].max() + 5
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=1.0)
    ax[1].set_xlabel("Measured Settled T_hot_mean (°C)")
    ax[1].set_ylabel("PyTorch CNN Predicted (°C)")
    ax[1].set_title(f"Specimen Hot-Zone Mean (dt>=150ms)\nLOSO MAE = {e_hot.mean():.2f} °C")

    xs = np.linspace(0, 6, 300)
    ax[2].plot(xs, [100 * np.mean(e_hot <= x) for x in xs], color="#1971c2", lw=2.2, label=f"T_hot_mean (MAE {e_hot.mean():.2f} °C)")
    ax[2].plot(xs, [100 * np.mean(e_top9 <= x) for x in xs], color="#e8590c", lw=2.2, label=f"T_top9 (MAE {e_top9.mean():.2f} °C)")
    ax[2].axvline(0.5, color="#2b8a3e", ls="--", lw=1.5, label="0.5 °C target")
    ax[2].axvline(1.0, color="#868e96", ls=":", lw=1.2, label="1.0 °C")
    ax[2].set_xlabel("Absolute Error Threshold (°C)")
    ax[2].set_ylabel("Held-Out Predictions Within Threshold (%)")
    ax[2].set_title("Cumulative Accuracy vs. ±0.5 °C Target")
    ax[2].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_pytorch_cnn_accuracy_vs_target.png", dpi=160)
    plt.close(fig)
    print(f"Saved PyTorch CNN diagnostic figures to {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
