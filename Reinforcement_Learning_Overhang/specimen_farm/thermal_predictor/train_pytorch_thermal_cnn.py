#!/usr/bin/env python3
"""PyTorch CUDA Spatio-Temporal 2D Thermal Image -> Next-Layer Predictor.

Trains a compact FiLM-conditioned Residual 2D CNN + 2D Thermal Decoder on the last
W=3 aligned 36x28 thermal images (+ process controls, geometry, layer time, and
capture wait cap_dt) to predict:
  1. Next-capture scalar temperatures: [T_top9_roi, T_p95_roi, T_hot_mean]
  2. Full next-capture 36x28 2D thermal image crop (ΔT above bed background)

Evaluated strictly via Leave-One-Specimen-Out (LOSO) cross-validation across all
specimens, comparing:
  - Target cap_dt KNOWN (isolates pure physical + spatial predictability from timing phase)
  - Target cap_dt SET TO SETTLED ASYMPTOTE (realistic MPC inference without knowing random
    next-frame camera phase, evaluated on settled target frames >= 145 ms and >= 155 ms)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

WINDOW = 3  # use last 3 thermal pictures (k-2, k-1, k) to predict k+1
CROP_H, CROP_W = 36, 28


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_samples(npz_path: Path) -> Dict[str, np.ndarray]:
    """Construct (image_stack, tab_features, y_scalars, y_img, metadata) for all k -> k+1."""
    d = np.load(npz_path, allow_pickle=False)
    crops = d["crops"]                # (N, 36, 28)
    sidx = d["specimen_idx"]
    snames = d["specimen_names"]
    layer = d["layer"]
    z = d["z_mm"]
    lt = d["layer_time_s"]
    cap_dt = d["cap_dt_ms"]
    noz = d["nozzle_c"]
    fan = d["fan_pct"]
    flow = d["flow"]
    bed = d["bed_setpoint_c"]
    slot_y = d["slot_y_mm"]
    bg = d["T_bg"]
    t_top9 = d["T_top9_roi"]
    t_p95 = d["T_p95_roi"]
    t_hot = d["T_hot_mean"]

    # Fixed CoordConv grid in [-1, 1]
    rr = np.linspace(-1.0, 1.0, CROP_H, dtype=np.float32)[:, None]
    cc = np.linspace(-1.0, 1.0, CROP_W, dtype=np.float32)[None, :]
    coord_r = np.broadcast_to(rr, (CROP_H, CROP_W))
    coord_c = np.broadcast_to(cc, (CROP_H, CROP_W))

    X_img_list, X_tab_list, y_sc_list, y_img_list = [], [], [], []
    meta_sidx, meta_dt_next, meta_bg_next, meta_z_next = [], [], [], []
    meta_layer_next, meta_t9_prev, meta_thot_prev = [], [], []

    for s_i in np.unique(sidx):
        idx = np.where(sidx == s_i)[0]
        # Ensure sorted by layer
        order = np.argsort(layer[idx])
        idx = idx[order]
        for pos in range(WINDOW - 1, len(idx) - 1):
            i_prev = idx[pos - WINDOW + 1 : pos + 1]  # length 3: [k-2, k-1, k]
            i_curr = idx[pos]
            i_next = idx[pos + 1]
            if layer[i_next] - layer[i_curr] != 2:
                continue

            # 2D channels: 3x (crop - bg)/100, 1x (crop_k - crop_{k-1})/50, 2x CoordConv = 6 ch
            d_crops = np.stack([(crops[j] - bg[j]) / 100.0 for j in i_prev], axis=0)  # (3, H, W)
            diff_last = ((crops[i_curr] - bg[i_curr]) - (crops[i_prev[-2]] - bg[i_prev[-2]])) / 50.0
            img_stack = np.concatenate(
                [d_crops, diff_last[None, :, :], coord_r[None, :, :], coord_c[None, :, :]],
                axis=0,
            ).astype(np.float32)

            # Tabular context vector (last element is cap_dt_{k+1} so we can evaluate with/without!)
            lt_c = float(np.clip(lt[i_curr], 0.5, 15.0))
            lt_n = float(np.clip(lt[i_next], 0.5, 15.0))
            fan_s = (float(fan[i_curr]) - 10.0) / 5.0
            tab = np.array(
                [
                    (float(noz[i_curr]) - 260.0) / 10.0,
                    fan_s,
                    fan_s ** 2,
                    (float(flow[i_curr]) - 1.0) / 0.05,
                    (float(bed[i_curr]) - 100.0) / 10.0,
                    (float(slot_y[i_curr]) - 100.0) / 50.0,
                    (float(z[i_next]) - 31.6) / 13.0,
                    ((float(z[i_next]) - 31.6) / 13.0) ** 2,
                    lt_c - 3.0,
                    (1.0 / lt_c) - (1.0 / 3.0),
                    lt_n - 3.0,
                    (1.0 / lt_n) - (1.0 / 3.0),
                    (float(bg[i_curr]) - 90.0) / 10.0,
                    *[(float(t_top9[j]) - 150.0) / 40.0 for j in i_prev],
                    *[(float(t_hot[j]) - 120.0) / 30.0 for j in i_prev],
                    *[(float(cap_dt[j]) - 135.0) / 30.0 for j in i_prev],
                    (float(cap_dt[i_next]) - 135.0) / 30.0,       # index -2: cap_dt_next
                    ((float(cap_dt[i_next]) - 135.0) / 30.0) ** 2, # index -1: cap_dt_next^2
                ],
                dtype=np.float32,
            )

            y_sc = np.array(
                [float(t_top9[i_next]), float(t_p95[i_next]), float(t_hot[i_next])],
                dtype=np.float32,
            )
            y_im = ((crops[i_next] - bg[i_next]) / 100.0).astype(np.float32)

            X_img_list.append(img_stack)
            X_tab_list.append(tab)
            y_sc_list.append(y_sc)
            y_img_list.append(y_im)
            meta_sidx.append(int(s_i))
            meta_dt_next.append(float(cap_dt[i_next]))
            meta_bg_next.append(float(bg[i_next]))
            meta_z_next.append(float(z[i_next]))
            meta_layer_next.append(int(layer[i_next]))
            meta_t9_prev.append(float(t_top9[i_curr]))
            meta_thot_prev.append(float(t_hot[i_curr]))

    return {
        "X_img": np.stack(X_img_list, axis=0),
        "X_tab": np.stack(X_tab_list, axis=0),
        "y_sc": np.stack(y_sc_list, axis=0),
        "y_img": np.stack(y_img_list, axis=0),
        "specimen_idx": np.asarray(meta_sidx, dtype=np.int32),
        "specimen_names": snames,
        "cap_dt_next": np.asarray(meta_dt_next, dtype=np.float32),
        "bg_next": np.asarray(meta_bg_next, dtype=np.float32),
        "z_next": np.asarray(meta_z_next, dtype=np.float32),
        "layer_next": np.asarray(meta_layer_next, dtype=np.int32),
    }


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.silu(h + self.skip(x))


class ThermalSpatioTemporalNet(nn.Module):
    """FiLM-conditioned 2D Residual ConvNet predicting next-layer scalars + 2D thermal frame."""

    def __init__(self, in_ch: int, tab_dim: int) -> None:
        super().__init__()
        cond_dim = 64
        self.tab_enc = nn.Sequential(
            nn.Linear(tab_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        # Encoder: (6, 36, 28) -> (24, 36, 28) -> (48, 18, 14) -> (64, 9, 7)
        self.b1 = FiLMResBlock(in_ch, 24, cond_dim, stride=1)
        self.b2 = FiLMResBlock(24, 48, cond_dim, stride=2)
        self.b3 = FiLMResBlock(48, 64, cond_dim, stride=2)

        # Scalar prediction head (combines global avg + max pooling + tabular skip)
        self.scalar_head = nn.Sequential(
            nn.Linear(64 * 2 + cond_dim, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 3),
        )
        # Direct linear skip from tabular features for stable extrapolation
        self.tab_skip = nn.Linear(tab_dim, 3)

        # Compact 2D thermal image decoder using fast bilinear upsample + Conv2d
        self.dec1 = FiLMResBlock(64 + 48, 32, cond_dim, stride=1)
        self.dec2 = FiLMResBlock(32 + 24, 16, cond_dim, stride=1)
        self.out_img = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x_img: torch.Tensor, x_tab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = self.tab_enc(x_tab)
        f1 = self.b1(x_img, cond)       # (B, 24, 36, 28)
        f2 = self.b2(f1, cond)          # (B, 48, 18, 14)
        f3 = self.b3(f2, cond)          # (B, 64, 9, 7)

        pool_avg = f3.mean(dim=(2, 3))
        pool_max = f3.amax(dim=(2, 3))
        feat = torch.cat([pool_avg, pool_max, cond], dim=-1)
        pred_sc = self.scalar_head(feat) + self.tab_skip(x_tab)

        u1 = F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, f2], dim=1), cond)
        u2 = F.interpolate(u1, size=f1.shape[2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, f1], dim=1), cond)
        pred_img = self.out_img(u2).squeeze(1)  # (B, 36, 28)
        return pred_sc, pred_img


def augment_batch(x_img: torch.Tensor, y_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric horizontal flip along width (column axis) — zero CUDA sync."""
    if np.random.random() < 0.5:
        x_img = torch.flip(x_img, dims=[-1]).clone()
        x_img[:, 5] = -x_img[:, 5]
        y_img = torch.flip(y_img, dims=[-1])
    return x_img, y_img


def train_one_fold(
    data: Dict[str, np.ndarray],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    device: torch.device,
    epochs: int = 160,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, ThermalSpatioTemporalNet, Dict[str, np.ndarray]]:
    set_seed(seed)

    # Standardize scalar targets & tabular inputs strictly on training fold
    tab_tr = data["X_tab"][train_mask]
    tab_va = data["X_tab"][val_mask]
    tab_mu = tab_tr.mean(axis=0, keepdims=True)
    tab_sd = np.maximum(tab_tr.std(axis=0, keepdims=True), 1e-4)
    tab_tr_n = ((tab_tr - tab_mu) / tab_sd).astype(np.float32)
    tab_va_n = ((tab_va - tab_mu) / tab_sd).astype(np.float32)

    y_tr = data["y_sc"][train_mask]
    y_mu = y_tr.mean(axis=0, keepdims=True)
    y_sd = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-4)
    y_tr_n = ((y_tr - y_mu) / y_sd).astype(np.float32)

    # Preload the entire fold (~15 MB) straight into GPU VRAM for zero DataLoader overhead
    x_im_all = torch.from_numpy(data["X_img"][train_mask]).to(device)
    x_tab_all = torch.from_numpy(tab_tr_n).to(device)
    y_sc_all = torch.from_numpy(y_tr_n).to(device)
    y_im_all = torch.from_numpy(data["y_img"][train_mask]).to(device)
    n_tr = x_im_all.shape[0]

    model = ThermalSpatioTemporalNet(in_ch=data["X_img"].shape[1], tab_dim=tab_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b_idx = perm[start : start + batch_size]
            bx_im = x_im_all[b_idx]
            bx_tab = x_tab_all[b_idx]
            by_sc = y_sc_all[b_idx]
            by_im = y_im_all[b_idx]
            bx_im, by_im = augment_batch(bx_im, by_im)

            pred_sc, pred_im = model(bx_im, bx_tab)
            loss_sc = F.smooth_l1_loss(pred_sc, by_sc, beta=0.10)
            px_w = 1.0 + 3.0 * (by_im > 0.15).float()
            loss_im = (px_w * F.smooth_l1_loss(pred_im, by_im, beta=0.05, reduction="none")).mean()
            loss = 3.0 * loss_sc + 0.5 * loss_im

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vx_im = torch.from_numpy(data["X_img"][val_mask]).to(device)
        vx_tab = torch.from_numpy(tab_va_n).to(device)
        vp_sc, vp_im = model(vx_im, vx_tab)
        pred_sc = vp_sc.cpu().numpy() * y_sd + y_mu
        pred_im = vp_im.cpu().numpy()

    norm_stats = {"tab_mu": tab_mu, "tab_sd": tab_sd, "y_mu": y_mu, "y_sd": y_sd}
    return pred_sc, pred_im, model, norm_stats


def summarize_errors(
    y_true_sc: np.ndarray,
    y_pred_sc: np.ndarray,
    y_true_im: np.ndarray,
    y_pred_im: np.ndarray,
    mask: np.ndarray,
    label: str,
) -> Dict[str, object]:
    yt = y_true_sc[mask]
    yp = y_pred_sc[mask]
    names = ["T_top9_roi", "T_p95_roi", "T_hot_mean"]
    out: Dict[str, object] = {"subset": label, "n_frames": int(mask.sum())}
    for j, name in enumerate(names):
        e = np.abs(yp[:, j] - yt[:, j])
        r2 = float(1.0 - np.sum((yp[:, j] - yt[:, j]) ** 2) / np.sum((yt[:, j] - np.mean(yt[:, j])) ** 2))
        out[f"{name}_MAE_C"] = round(float(np.mean(e)), 3)
        out[f"{name}_med_C"] = round(float(np.median(e)), 3)
        out[f"{name}_pct_le_0.5C"] = round(float(100.0 * np.mean(e <= 0.5)), 1)
        out[f"{name}_pct_le_1.0C"] = round(float(100.0 * np.mean(e <= 1.0)), 1)
        out[f"{name}_pct_le_2.0C"] = round(float(100.0 * np.mean(e <= 2.0)), 1)
        out[f"{name}_R2"] = round(r2, 4)

    # 2D thermal image pixel-by-pixel MAE (in degrees C; scaled by 100)
    im_err = np.abs(y_pred_im[mask] - y_true_im[mask]) * 100.0
    hot_px = y_true_im[mask] > 0.15  # > 15 C above bed
    out["img2d_all_px_MAE_C"] = round(float(np.mean(im_err)), 3)
    out["img2d_specimen_px_MAE_C"] = round(float(np.mean(im_err[hot_px])), 3) if hot_px.any() else None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of specimen-disjoint CV folds (0 or >=n for full LOSO)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = build_samples(args.dataset)
    n_samples = len(data["y_sc"])
    uniq_sids = np.unique(data["specimen_idx"])
    n_folds = len(uniq_sids) if (args.cv_folds <= 0 or args.cv_folds >= len(uniq_sids)) else args.cv_folds
    # Group specimens into n_folds balanced specimen-disjoint folds
    fold_groups: List[np.ndarray] = [uniq_sids[f::n_folds] for f in range(n_folds)]
    print(f"Built {n_samples} next-capture (2-layer) transitions across {len(uniq_sids)} specimens ({n_folds}-fold specimen-disjoint CV).")

    t0 = time.time()
    oof_sc_known = np.zeros_like(data["y_sc"])
    oof_im_known = np.zeros_like(data["y_img"])
    oof_sc_fixed160 = np.zeros_like(data["y_sc"])
    oof_im_fixed160 = np.zeros_like(data["y_img"])

    per_spec_rows = []
    for fold_i, hold_group in enumerate(fold_groups):
        val_mask = np.isin(data["specimen_idx"], hold_group)
        tr_mask = ~val_mask
        p_sc, p_im, model, norm = train_one_fold(
            data, tr_mask, val_mask, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed + int(fold_i)
        )
        oof_sc_known[val_mask] = p_sc
        oof_im_known[val_mask] = p_im

        # Also evaluate the SAME trained model with cap_dt_next fixed at 160 ms (blind to actual cap_dt_next!)
        tab_blind = data["X_tab"][val_mask].copy()
        dt_norm_160 = (160.0 - 135.0) / 30.0
        tab_blind[:, -2] = dt_norm_160
        tab_blind[:, -1] = dt_norm_160 ** 2
        tab_blind_n = ((tab_blind - norm["tab_mu"]) / norm["tab_sd"]).astype(np.float32)
        with torch.no_grad():
            vx_im = torch.from_numpy(data["X_img"][val_mask]).to(device)
            vx_tab = torch.from_numpy(tab_blind_n).to(device)
            bp_sc, bp_im = model(vx_im, vx_tab)
            oof_sc_fixed160[val_mask] = bp_sc.cpu().numpy() * norm["y_sd"] + norm["y_mu"]
            oof_im_fixed160[val_mask] = bp_im.cpu().numpy()

        for hold_s in hold_group:
            sname = str(data["specimen_names"][hold_s])
            s_settled = (data["specimen_idx"] == hold_s) & (data["cap_dt_next"] >= 145.0)
            e_t9 = float(np.mean(np.abs(oof_sc_known[s_settled, 0] - data["y_sc"][s_settled, 0])))
            e_hot = float(np.mean(np.abs(oof_sc_known[s_settled, 2] - data["y_sc"][s_settled, 2])))
            e_im = float(np.mean(np.abs(oof_im_known[s_settled] - data["y_img"][s_settled]) * 100.0))
            per_spec_rows.append(
                {
                    "specimen_id": sname,
                    "n_settled": int(s_settled.sum()),
                    "T_top9_MAE_C": round(e_t9, 3),
                    "T_hot_mean_MAE_C": round(e_hot, 3),
                    "img2d_all_px_MAE_C": round(e_im, 3),
                }
            )
        f_settled = val_mask & (data["cap_dt_next"] >= 145.0)
        fe_t9 = float(np.mean(np.abs(oof_sc_known[f_settled, 0] - data["y_sc"][f_settled, 0])))
        fe_hot = float(np.mean(np.abs(oof_sc_known[f_settled, 2] - data["y_sc"][f_settled, 2])))
        fe_im = float(np.mean(np.abs(oof_im_known[f_settled] - data["y_img"][f_settled]) * 100.0))
        print(f"  Fold {fold_i+1:2d}/{n_folds} ({len(hold_group)} specs): settled T_top9={fe_t9:.2f}C | T_hot_mean={fe_hot:.2f}C | 2D_img={fe_im:.2f}C")

    elapsed = time.time() - t0
    print(f"Finished {n_folds}-fold specimen-disjoint CV in {elapsed:.1f}s")

    # Train final full-dataset model checkpoint for deployment
    all_mask = np.ones(n_samples, dtype=bool)
    _, _, full_model, full_norm = train_one_fold(
        data, all_mask, all_mask, device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed
    )
    torch.save(
        {
            "model_state_dict": full_model.state_dict(),
            "norm_stats": {k: v.tolist() for k, v in full_norm.items()},
            "in_ch": int(data["X_img"].shape[1]),
            "tab_dim": int(data["X_tab"].shape[1]),
            "window": WINDOW,
            "crop_shape": [CROP_H, CROP_W],
            "n_specimens": int(len(uniq_sids)),
        },
        args.output_dir / "pytorch_thermal_cnn.pt",
    )

    dt_next = data["cap_dt_next"]
    summaries = [
        summarize_errors(data["y_sc"], oof_sc_known, data["y_img"], oof_im_known, all_mask, "ALL frames (cap_dt_next known)"),
        summarize_errors(data["y_sc"], oof_sc_known, data["y_img"], oof_im_known, dt_next >= 145.0, "Settled >=145ms (cap_dt_next known)"),
        summarize_errors(data["y_sc"], oof_sc_known, data["y_img"], oof_im_known, dt_next >= 155.0, "Fully settled >=155ms (cap_dt_next known)"),
        summarize_errors(data["y_sc"], oof_sc_fixed160, data["y_img"], oof_im_fixed160, dt_next >= 145.0, "Settled >=145ms (blind: cap_dt fixed 160ms)"),
        summarize_errors(data["y_sc"], oof_sc_fixed160, data["y_img"], oof_im_fixed160, dt_next >= 155.0, "Fully settled >=155ms (blind: cap_dt fixed 160ms)"),
    ]

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": round(elapsed, 2),
        "epochs": args.epochs,
        "n_specimens": int(len(uniq_sids)),
        "n_transitions": int(n_samples),
        "summaries": summaries,
        "per_specimen": per_spec_rows,
    }
    (args.output_dir / "pytorch_cnn_loso_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "pytorch_cnn_oof_predictions.npz",
        y_true_sc=data["y_sc"],
        y_pred_sc_known=oof_sc_known,
        y_pred_sc_fixed160=oof_sc_fixed160,
        y_true_im=data["y_img"],
        y_pred_im_known=oof_im_known,
        specimen_idx=data["specimen_idx"],
        specimen_names=data["specimen_names"],
        cap_dt_next=data["cap_dt_next"],
        z_next=data["z_next"],
        layer_next=data["layer_next"],
        bg_next=data["bg_next"],
    )

    print("\n=== PYTORCH 2D SPATIO-TEMPORAL CNN — LOSO CV SUMMARY ===")
    for s in summaries:
        print(
            f"  [{s['subset']}] (n={s['n_frames']}): "
            f"T_top9={s['T_top9_roi_MAE_C']:.2f}C (<=0.5C: {s['T_top9_roi_pct_le_0.5C']}%, <=1C: {s['T_top9_roi_pct_le_1.0C']}%) | "
            f"T_hot_mean={s['T_hot_mean_MAE_C']:.2f}C (<=0.5C: {s['T_hot_mean_pct_le_0.5C']}%, <=1C: {s['T_hot_mean_pct_le_1.0C']}%) | "
            f"2D_img={s['img2d_all_px_MAE_C']:.2f}C (specimen_px={s['img2d_specimen_px_MAE_C']:.2f}C)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
