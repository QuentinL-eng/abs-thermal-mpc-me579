#!/usr/bin/env python3
"""Compare V1 vs V2 Lenovo RTX 4070 models on the locked 10% Control Set."""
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
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/piece1_thermal_predictor"))
    args = parser.parse_args()

    r1 = json.loads((args.data_dir / "lenovo_control_eval_report.json").read_text())
    r2 = json.loads((args.data_dir / "lenovo_v2_control_eval_report.json").read_text())
    p2 = np.load(args.data_dir / "lenovo_v2_control_predictions.npz", allow_pickle=False)
    fig_dir = args.data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Fig 9: V1 vs V2 Control Set Progression + Cumulative Error vs 0.5 C ---
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.7))

    labels = ["Ridge\n+cap_dt", "V1\nResMLP", "V1\n2D CNN", "V2\nSeqGRU", "V2\n2DCNN-GRU", "V2\nHybrid"]
    s1 = r1["control_set_settled_known_dt"]
    s2 = r2["control_set_settled_known_dt"]
    mae_t9 = [
        s1["Ridge Linear (+cap_dt)"]["T_top9_roi_MAE_C"],
        s1["PyTorch ResMLP (5-ens)"]["T_top9_roi_MAE_C"],
        s1["PyTorch 2D FiLM-CNN (5-ens)"]["T_top9_roi_MAE_C"],
        s2["V2-A PhysicsFactorizedSeqNet"]["T_top9_roi_MAE_C"],
        s2["V2-B SpatioTemporal2DCNN_GRU"]["T_top9_roi_MAE_C"],
        s2["V2-C Hybrid Physics Ensemble"]["T_top9_roi_MAE_C"],
    ]
    mae_hot = [
        s1["Ridge Linear (+cap_dt)"]["T_hot_mean_MAE_C"],
        s1["PyTorch ResMLP (5-ens)"]["T_hot_mean_MAE_C"],
        s1["PyTorch 2D FiLM-CNN (5-ens)"]["T_hot_mean_MAE_C"],
        s2["V2-A PhysicsFactorizedSeqNet"]["T_hot_mean_MAE_C"],
        s2["V2-B SpatioTemporal2DCNN_GRU"]["T_hot_mean_MAE_C"],
        s2["V2-C Hybrid Physics Ensemble"]["T_hot_mean_MAE_C"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax[0].bar(x - w / 2, mae_t9, width=w, color="#e8590c", label="Peak Weld (T_top9)")
    b2 = ax[0].bar(x + w / 2, mae_hot, width=w, color="#1971c2", label="Hot-Zone Mean (T_hot)")
    ax[0].axhline(0.5, color="#2b8a3e", ls="--", lw=1.4, label="0.5 °C target")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax[0].text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labels, fontsize=8.5)
    ax[0].set_ylabel("Untouched Control Set MAE (°C)")
    ax[0].set_title("Model Progression on Locked Control Set\n(Settled frames, n = 164)")
    ax[0].legend(fontsize=8)

    # Panel 2: V2 Per-Specimen Control Comparison (V1 Hybrid vs V2 Hybrid on T_hot_mean & T_top9)
    pc1 = {row["specimen_id"]: row for row in r1["per_control_specimen"]}
    pc2 = {row["specimen_id"]: row for row in r2["per_control_specimen"]}
    sids = sorted(pc2.keys())
    y = np.arange(len(sids))
    ax[1].barh(y - 0.18, [pc1[s]["hybrid_T_hot_MAE"] for s in sids], height=0.34, color="#74c0fc", label="V1 Hybrid T_hot")
    ax[1].barh(y + 0.18, [pc2[s]["v2_hyb_T_hot_MAE"] for s in sids], height=0.34, color="#1864ab", label="V2 Hybrid T_hot")
    ax[1].axvline(0.5, color="#2b8a3e", ls="--", lw=1.4, label="0.5 °C target")
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([s.split("_")[1] for s in sids])
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Control Set T_hot_mean MAE (°C)")
    ax[1].set_title("Per-Specimen Improvement (V1 → V2)")
    ax[1].legend(fontsize=8)

    # Panel 3: V2 Cumulative Accuracy vs 0.5 C Target (Settled Control Set)
    msk = p2["mask"].copy()
    msk[:, :2] = False
    set_m = msk & (p2["cap_dt_next"] >= 145.0)
    yt = p2["y_true_sc"][set_m]
    yp = p2["pred_hyb_k"][set_m]
    e_hot = np.abs(yp[:, 2] - yt[:, 2])
    e_t9 = np.abs(yp[:, 0] - yt[:, 0])
    xs = np.linspace(0, 4.0, 250)
    ax[2].plot(xs, [100 * np.mean(e_hot <= v) for v in xs], color="#1864ab", lw=2.3, label=f"V2 Hybrid T_hot (MAE {e_hot.mean():.2f}°C, med {np.median(e_hot):.2f}°C)")
    ax[2].plot(xs, [100 * np.mean(e_t9 <= v) for v in xs], color="#e8590c", lw=2.3, label=f"V2 Hybrid T_top9 (MAE {e_t9.mean():.2f}°C, med {np.median(e_t9):.2f}°C)")
    ax[2].axvline(0.5, color="#2b8a3e", ls="--", lw=1.4, label="0.5 °C target")
    ax[2].axvline(1.0, color="#868e96", ls=":", lw=1.2, label="1.0 °C")
    ax[2].set_xlabel("Absolute Error Threshold (°C)")
    ax[2].set_ylabel("Control Frames Within Threshold (%)")
    ax[2].set_title("V2 Control Set Cumulative Accuracy")
    ax[2].legend(fontsize=7.8)

    fig.suptitle("V2 Full-History Causal GRU + Multiplicative Physics Settling vs. V1 (Locked 10% Control Set)", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_v2_vs_v1_control_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved V2 vs V1 comparison figure to {fig_dir / 'fig09_v2_vs_v1_control_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
