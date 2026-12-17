#!/usr/bin/env python3
"""Plot Lenovo RTX 4070 PyTorch ensemble performance on the locked 10% Control Set."""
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

    rep = json.loads((args.data_dir / "lenovo_control_eval_report.json").read_text())
    pred = np.load(args.data_dir / "lenovo_control_predictions.npz", allow_pickle=False)
    fig_dir = args.data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    dt = pred["cap_dt_next"]
    settled = dt >= 145.0
    yt = pred["y_true_sc"][settled]
    yp_hyb = pred["pred_hyb_k"][settled]
    yp_sd = pred["pred_hyb_sd_k"][settled]
    yp_ridge = pred["pred_ridge_k"][settled]

    # --- Fig 7: Control Set Model Comparison + Parity + Error CDF ---
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Model comparison bar chart on settled control frames
    models = ["Persistence", "Ridge Linear (+cap_dt)", "PyTorch ResMLP (5-ens)", "PyTorch 2D FiLM-CNN (5-ens)", "PyTorch Hybrid Ensemble"]
    short_labels = ["Persist", "Ridge\n+cap_dt", "PyTorch\nResMLP", "PyTorch\n2D CNN", "PyTorch\nHybrid"]
    res = rep["control_set_settled_known_dt"]
    mae_t9 = [res[m]["T_top9_roi_MAE_C"] for m in models]
    mae_hot = [res[m]["T_hot_mean_MAE_C"] for m in models]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax[0].bar(x - w / 2, mae_t9, width=w, color="#e8590c", label="Peak Weld (T_top9)")
    b2 = ax[0].bar(x + w / 2, mae_hot, width=w, color="#1971c2", label="Hot-Zone Mean (T_hot)")
    ax[0].axhline(0.5, color="#2b8a3e", ls="--", lw=1.3, label="0.5 °C target")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax[0].text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(short_labels, fontsize=8.5)
    ax[0].set_ylabel("Untouched Control Set MAE (°C)")
    ax[0].set_title(f"Control Set ({rep['n_control_specimens']} held-out runs, settled)")
    ax[0].legend(fontsize=8)

    # Panel 2: Hybrid Ensemble parity with +/- 2 SD error bars on T_hot_mean & T_top9
    ax[1].errorbar(yt[:, 0], yp_hyb[:, 0], yerr=2 * yp_sd[:, 0], fmt="o", ms=3.5, alpha=0.5, color="#e8590c", elinewidth=0.7, label=f"T_top9 (MAE {np.mean(np.abs(yp_hyb[:,0]-yt[:,0])):.2f} °C)")
    ax[1].errorbar(yt[:, 2], yp_hyb[:, 2], yerr=2 * yp_sd[:, 2], fmt="o", ms=3.5, alpha=0.6, color="#1971c2", elinewidth=0.7, label=f"T_hot_mean (MAE {np.mean(np.abs(yp_hyb[:,2]-yt[:,2])):.2f} °C)")
    lo = min(yt[:, 2].min(), yp_hyb[:, 2].min()) - 5
    hi = max(yt[:, 0].max(), yp_hyb[:, 0].max()) + 5
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=1.0)
    ax[1].set_xlabel("Measured Settled Temp (°C)")
    ax[1].set_ylabel("PyTorch Hybrid Predicted (°C)")
    ax[1].set_title("Control Set Parity (±2σ Ensemble Uncertainty)")
    ax[1].legend(fontsize=8.5)

    # Panel 3: Error CDF vs 0.5 C target
    xs = np.linspace(0, 5.0, 250)
    e_hyb_hot = np.abs(yp_hyb[:, 2] - yt[:, 2])
    e_hyb_t9 = np.abs(yp_hyb[:, 0] - yt[:, 0])
    e_rdg_hot = np.abs(yp_ridge[:, 2] - yt[:, 2])
    ax[2].plot(xs, [100 * np.mean(e_hyb_hot <= v) for v in xs], color="#1971c2", lw=2.2, label=f"Hybrid T_hot (MAE {e_hyb_hot.mean():.2f} °C)")
    ax[2].plot(xs, [100 * np.mean(e_rdg_hot <= v) for v in xs], color="#74c0fc", lw=1.6, ls="--", label=f"Ridge T_hot (MAE {e_rdg_hot.mean():.2f} °C)")
    ax[2].plot(xs, [100 * np.mean(e_hyb_t9 <= v) for v in xs], color="#e8590c", lw=2.2, label=f"Hybrid T_top9 (MAE {e_hyb_t9.mean():.2f} °C)")
    ax[2].axvline(0.5, color="#2b8a3e", ls="--", lw=1.4, label="0.5 °C target")
    ax[2].axvline(1.0, color="#868e96", ls=":", lw=1.2, label="1.0 °C")
    ax[2].set_xlabel("Absolute Error Threshold (°C)")
    ax[2].set_ylabel("Control Frames Within Threshold (%)")
    ax[2].set_title("Control Set Cumulative Accuracy")
    ax[2].legend(fontsize=8)

    fig.suptitle(f"Lenovo RTX 4070 PyTorch Models — Untouched 10% Control Set ({rep['n_train_specimens']} Train / {rep['n_control_specimens']} Control)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_lenovo_control_set_evaluation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Fig 8: All 7 Untouched Control Specimens — True vs Predicted Trajectories ---
    snames = pred["specimen_names"]
    sidx = pred["specimen_idx"]
    z = pred["z_next"]
    uniq = np.unique(sidx)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    axes_flat = axes.ravel()
    for i, si in enumerate(uniq):
        if i >= len(axes_flat):
            break
        ax_i = axes_flat[i]
        m = (sidx == si) & settled
        ord_i = np.argsort(z[m])
        zm = z[m][ord_i]
        yt9 = pred["y_true_sc"][m, 0][ord_i]
        yp9 = pred["pred_hyb_k"][m, 0][ord_i]
        yth = pred["y_true_sc"][m, 2][ord_i]
        yph = pred["pred_hyb_k"][m, 2][ord_i]
        ax_i.plot(zm, yt9, "o", ms=3.5, color="#212529", label="True T_top9")
        ax_i.plot(zm, yp9, "-", lw=1.8, color="#e8590c", label="Pred T_top9")
        ax_i.plot(zm, yth, "s", ms=3.0, color="#495057", label="True T_hot")
        ax_i.plot(zm, yph, "-", lw=1.8, color="#1971c2", label="Pred T_hot")
        sname = str(snames[si]).split("_")[1]
        mae9 = float(np.mean(np.abs(yp9 - yt9)))
        maeh = float(np.mean(np.abs(yph - yth)))
        ax_i.set_title(f"{sname}: T_top9={mae9:.2f}°C | T_hot={maeh:.2f}°C", fontsize=9.5)
        ax_i.set_xlabel("z (mm)", fontsize=8.5)
        if i % 4 == 0:
            ax_i.set_ylabel("Temp (°C)", fontsize=8.5)
        if i == 0:
            ax_i.legend(fontsize=7.5)

    # Last panel: 2D thermal image showcase from the multi-factor interaction control run T060 (or last specimen)
    ax_last = axes_flat[-1]
    t_im = pred["y_true_im"][settled] * 100.0 + pred["bg_next"][settled][:, None, None]
    p_im = pred["pred_cnn_im_k"][settled] * 100.0 + pred["bg_next"][settled][:, None, None]
    px_mae = float(np.mean(np.abs(p_im - t_im)))
    err_map = np.mean(np.abs(p_im - t_im), axis=0)
    imh = ax_last.imshow(err_map, cmap="magma", vmin=0.0, vmax=6.0)
    ax_last.set_title(f"Mean 2D Pixel MAE Map\n(Control avg = {px_mae:.2f} °C)", fontsize=9.5)
    ax_last.set_xticks([]); ax_last.set_yticks([])
    fig.colorbar(imh, ax=ax_last, shrink=0.82, label="MAE (°C)")

    fig.suptitle("Untouched 10% Control Runs: Next-Layer Predictions Across All 7 Held-Out Specimens", y=0.99)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_lenovo_control_trajectories.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Lenovo control evaluation figures to {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
