#!/usr/bin/env python3
"""Train PyTorch thermal prediction models on the Lenovo RTX 4070 using a locked 90/10 train/control split.

Strictly isolates the ~10% Control Holdout specimens (from control_holdout_split.json):
  - Zero access during feature normalization, model training, early stopping, or ensemble blending.
  - Inside the ~90% Training set, runs 5-fold specimen-disjoint CV with validation early stopping
    to produce 5-model ensembles (giving both higher accuracy and predictive uncertainty).

Models compared on the exact same untouched Control Set:
  1. Persistence baseline (T[k+1] = T[k])
  2. Ridge Linear + cap_dt baseline
  3. PyTorch ThermalResMLP (5-fold ensemble on rich multi-lag spatial ROI + interaction features)
  4. PyTorch Thermal2DFiLMCNN (5-fold ensemble on aligned 36x28 2D thermal crops + 2D image decoder)
  5. PyTorch Hybrid Ensemble (OOF-optimal blend of ResMLP + 2D CNN)
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

WINDOW = 3
CROP_H, CROP_W = 36, 28


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_samples(npz_path: Path) -> Dict[str, np.ndarray]:
    """Build aligned 2D image stacks + rich physical/ROI tabular vectors for all k -> k+1."""
    d = np.load(npz_path, allow_pickle=False)
    crops = d["crops"].astype(np.float32)  # (N, 36, 28)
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
    slot_x = d["slot_x_mm"]
    slot_y = d["slot_y_mm"]
    bg = d["T_bg"]
    t_max = d["T_max_roi"]
    t_top9 = d["T_top9_roi"]
    t_top25 = d["T_top25_roi"]
    t_p95 = d["T_p95_roi"]
    t_hot = d["T_hot_mean"]

    # Derive additional spatial distribution summaries directly from the 36x28 crops
    diff_crop = crops - bg[:, None, None]
    hot_area = (diff_crop > 15.0).sum(axis=(1, 2)).astype(np.float32) / 500.0
    very_hot_area = (diff_crop > 40.0).sum(axis=(1, 2)).astype(np.float32) / 200.0
    crop_p90 = np.percentile(crops.reshape(len(crops), -1), 90, axis=1).astype(np.float32)
    crop_std = np.std(diff_crop.reshape(len(crops), -1), axis=1).astype(np.float32)

    rr = np.linspace(-1.0, 1.0, CROP_H, dtype=np.float32)[:, None]
    cc = np.linspace(-1.0, 1.0, CROP_W, dtype=np.float32)[None, :]
    coord_r = np.broadcast_to(rr, (CROP_H, CROP_W))
    coord_c = np.broadcast_to(cc, (CROP_H, CROP_W))

    X_img_list, X_tab_list, y_sc_list, y_img_list = [], [], [], []
    meta_sidx, meta_dt_next, meta_bg_next, meta_z_next, meta_layer_next = [], [], [], [], []
    meta_prev_sc = []

    for s_i in np.unique(sidx):
        idx = np.where(sidx == s_i)[0]
        idx = idx[np.argsort(layer[idx])]
        for pos in range(WINDOW - 1, len(idx) - 1):
            i_prev = idx[pos - WINDOW + 1 : pos + 1]  # [k-2, k-1, k]
            i_curr = idx[pos]
            i_next = idx[pos + 1]
            if layer[i_next] - layer[i_curr] != 2:
                continue

            d_crops = np.stack([(crops[j] - bg[j]) / 100.0 for j in i_prev], axis=0)
            diff_last = ((crops[i_curr] - bg[i_curr]) - (crops[i_prev[-2]] - bg[i_prev[-2]])) / 50.0
            img_stack = np.concatenate(
                [d_crops, diff_last[None, :, :], coord_r[None, :, :], coord_c[None, :, :]],
                axis=0,
            ).astype(np.float32)

            noz_s = (float(noz[i_curr]) - 260.0) / 10.0
            fan_s = (float(fan[i_curr]) - 10.0) / 5.0
            flow_s = (float(flow[i_curr]) - 1.0) / 0.05
            bed_s = (float(bed[i_curr]) - 100.0) / 10.0
            sx_s = (float(slot_x[i_curr]) - 125.0) / 60.0
            sy_s = (float(slot_y[i_curr]) - 90.0) / 50.0
            zn = (float(z[i_next]) - 31.6) / 13.0
            lt_c = float(np.clip(lt[i_curr], 0.5, 15.0))
            lt_n = float(np.clip(lt[i_next], 0.5, 15.0))
            dt_prev_s = [(float(cap_dt[j]) - 135.0) / 30.0 for j in i_prev]
            dt_next_s = (float(cap_dt[i_next]) - 135.0) / 30.0

            # Settling-aware excess temperatures for last 3 frames
            d_top9 = [(float(t_top9[j]) - float(bg[j])) / 80.0 for j in i_prev]
            d_hot = [(float(t_hot[j]) - float(bg[j])) / 50.0 for j in i_prev]

            tab = np.array(
                [
                    # Process controls + nonlinear & multi-factor interaction terms
                    noz_s,
                    fan_s,
                    fan_s ** 2,
                    flow_s,
                    bed_s,
                    noz_s * fan_s,
                    noz_s * flow_s,
                    fan_s * flow_s,
                    # Bed slot & geometry / layer timing
                    sx_s,
                    sy_s,
                    zn,
                    zn ** 2,
                    lt_c - 3.0,
                    (1.0 / lt_c) - (1.0 / 3.0),
                    lt_n - 3.0,
                    (1.0 / lt_n) - (1.0 / 3.0),
                    (float(bg[i_curr]) - 90.0) / 10.0,
                    # Rich multi-lag ROI thermal history (k-2, k-1, k)
                    *[(float(t_max[j]) - 150.0) / 40.0 for j in i_prev],
                    *[(float(t_top9[j]) - 150.0) / 40.0 for j in i_prev],
                    *[(float(t_top25[j]) - 145.0) / 40.0 for j in i_prev],
                    *[(float(t_p95[j]) - 135.0) / 35.0 for j in i_prev],
                    *[(float(t_hot[j]) - 120.0) / 30.0 for j in i_prev],
                    *[(float(crop_p90[j]) - 115.0) / 30.0 for j in i_prev],
                    *[float(hot_area[j]) for j in i_prev],
                    *[float(very_hot_area[j]) for j in i_prev],
                    *[float(crop_std[j]) / 30.0 for j in i_prev],
                    # Capture settling lags & interactions with excess temp
                    *dt_prev_s,
                    *[d * d for d in dt_prev_s],
                    *[d * t for d, t in zip(dt_prev_s, d_top9)],
                    *[d * t for d, t in zip(dt_prev_s, d_hot)],
                    # LAST 4 FEATURES: target cap_dt_next terms (replaced cleanly for blind 160ms eval!)
                    dt_next_s,
                    dt_next_s ** 2,
                    dt_next_s * sy_s,
                    dt_next_s * d_top9[-1],
                ],
                dtype=np.float32,
            )

            y_sc = np.array([float(t_top9[i_next]), float(t_p95[i_next]), float(t_hot[i_next])], dtype=np.float32)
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
            meta_prev_sc.append([float(t_top9[i_curr]), float(t_p95[i_curr]), float(t_hot[i_curr])])

    return {
        "X_img": np.stack(X_img_list, axis=0),
        "X_tab": np.stack(X_tab_list, axis=0),
        "y_sc": np.stack(y_sc_list, axis=0),
        "y_img": np.stack(y_img_list, axis=0),
        "prev_sc": np.asarray(meta_prev_sc, dtype=np.float32),
        "specimen_idx": np.asarray(meta_sidx, dtype=np.int32),
        "specimen_names": snames,
        "cap_dt_next": np.asarray(meta_dt_next, dtype=np.float32),
        "bg_next": np.asarray(meta_bg_next, dtype=np.float32),
        "z_next": np.asarray(meta_z_next, dtype=np.float32),
        "layer_next": np.asarray(meta_layer_next, dtype=np.int32),
    }


def make_blind_tab(X_tab: np.ndarray, fixed_dt_ms: float = 160.0) -> np.ndarray:
    """Replace the last 4 cap_dt_next features with a fixed settled capture wait."""
    out = X_tab.copy()
    dt_s = (fixed_dt_ms - 135.0) / 30.0
    sy_s = out[:, 9]
    # Reconstruct d_top9[-1] isn't needed directly; use stored ratio from (t_top9[-1] - bg) approximation:
    # Actually index 16 is (bg-90)/10 and index 22 is (t_top9[k]-150)/40
    t9_k = out[:, 22] * 40.0 + 150.0
    bg_k = out[:, 16] * 10.0 + 90.0
    d_top9_k = (t9_k - bg_k) / 80.0
    out[:, -4] = dt_s
    out[:, -3] = dt_s ** 2
    out[:, -2] = dt_s * sy_s
    out[:, -1] = dt_s * d_top9_k
    return out


class ResBlockMLP(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ThermalResMLP(nn.Module):
    """Physics-guided Residual MLP with direct linear skip connection."""

    def __init__(self, tab_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Linear(tab_dim, hidden)
        self.b1 = ResBlockMLP(hidden, dropout=0.12)
        self.b2 = ResBlockMLP(hidden, dropout=0.12)
        self.out_head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.linear_skip = nn.Linear(tab_dim, 3)

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.b2(self.b1(self.in_proj(x_tab)))
        return self.out_head(h) + self.linear_skip(x_tab)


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


class Thermal2DFiLMCNN(nn.Module):
    """FiLM-conditioned 2D Residual ConvNet + 2D Thermal Image Decoder + Tabular Skip."""

    def __init__(self, in_ch: int, tab_dim: int) -> None:
        super().__init__()
        cond_dim = 96
        self.tab_enc = nn.Sequential(
            nn.Linear(tab_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.b1 = FiLMResBlock(in_ch, 24, cond_dim, stride=1)
        self.b2 = FiLMResBlock(24, 48, cond_dim, stride=2)
        self.b3 = FiLMResBlock(48, 64, cond_dim, stride=2)

        self.scalar_head = nn.Sequential(
            nn.Linear(64 * 2 + cond_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 3),
        )
        self.tab_skip = nn.Linear(tab_dim, 3)

        self.dec1 = FiLMResBlock(64 + 48, 32, cond_dim, stride=1)
        self.dec2 = FiLMResBlock(32 + 24, 16, cond_dim, stride=1)
        self.out_img = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x_img: torch.Tensor, x_tab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = self.tab_enc(x_tab)
        f1 = self.b1(x_img, cond)
        f2 = self.b2(f1, cond)
        f3 = self.b3(f2, cond)

        feat = torch.cat([f3.mean(dim=(2, 3)), f3.amax(dim=(2, 3)), cond], dim=-1)
        pred_sc = self.scalar_head(feat) + self.tab_skip(x_tab)

        u1 = F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, f2], dim=1), cond)
        u2 = F.interpolate(u1, size=f1.shape[2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, f1], dim=1), cond)
        pred_img = self.out_img(u2).squeeze(1)
        return pred_sc, pred_img


def augment_batch(x_img: torch.Tensor, y_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if np.random.random() < 0.5:
        x_img = torch.flip(x_img, dims=[-1]).clone()
        x_img[:, 5] = -x_img[:, 5]
        y_img = torch.flip(y_img, dims=[-1])
    return x_img, y_img


def train_resmlp_fold(
    data: Dict[str, np.ndarray],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    device: torch.device,
    epochs: int = 240,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Tuple[ThermalResMLP, Dict[str, np.ndarray], np.ndarray]:
    set_seed(seed)
    tab_tr, tab_va = data["X_tab"][tr_mask], data["X_tab"][va_mask]
    tab_mu = tab_tr.mean(axis=0, keepdims=True)
    tab_sd = np.maximum(tab_tr.std(axis=0, keepdims=True), 1e-4)
    y_tr, y_va = data["y_sc"][tr_mask], data["y_sc"][va_mask]
    y_mu = y_tr.mean(axis=0, keepdims=True)
    y_sd = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-4)

    x_tr_g = torch.from_numpy(((tab_tr - tab_mu) / tab_sd).astype(np.float32)).to(device)
    y_tr_g = torch.from_numpy(((y_tr - y_mu) / y_sd).astype(np.float32)).to(device)
    x_va_g = torch.from_numpy(((tab_va - tab_mu) / tab_sd).astype(np.float32)).to(device)
    y_va_g = torch.from_numpy(((y_va - y_mu) / y_sd).astype(np.float32)).to(device)

    model = ThermalResMLP(tab_dim=tab_tr.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    n_tr = x_tr_g.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            pred = model(x_tr_g[bi])
            loss = F.smooth_l1_loss(pred, y_tr_g[bi], beta=0.08)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(F.l1_loss(model(x_va_g), y_va_g).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_pred = model(x_va_g).cpu().numpy() * y_sd + y_mu
    return model, {"tab_mu": tab_mu, "tab_sd": tab_sd, "y_mu": y_mu, "y_sd": y_sd}, va_pred


def train_cnn_fold(
    data: Dict[str, np.ndarray],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    device: torch.device,
    epochs: int = 160,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Tuple[Thermal2DFiLMCNN, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    set_seed(seed)
    tab_tr, tab_va = data["X_tab"][tr_mask], data["X_tab"][va_mask]
    tab_mu = tab_tr.mean(axis=0, keepdims=True)
    tab_sd = np.maximum(tab_tr.std(axis=0, keepdims=True), 1e-4)
    y_tr, y_va = data["y_sc"][tr_mask], data["y_sc"][va_mask]
    y_mu = y_tr.mean(axis=0, keepdims=True)
    y_sd = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-4)

    x_im_tr = torch.from_numpy(data["X_img"][tr_mask]).to(device)
    x_tab_tr = torch.from_numpy(((tab_tr - tab_mu) / tab_sd).astype(np.float32)).to(device)
    y_sc_tr = torch.from_numpy(((y_tr - y_mu) / y_sd).astype(np.float32)).to(device)
    y_im_tr = torch.from_numpy(data["y_img"][tr_mask]).to(device)

    x_im_va = torch.from_numpy(data["X_img"][va_mask]).to(device)
    x_tab_va = torch.from_numpy(((tab_va - tab_mu) / tab_sd).astype(np.float32)).to(device)
    y_sc_va = torch.from_numpy(((y_va - y_mu) / y_sd).astype(np.float32)).to(device)

    model = Thermal2DFiLMCNN(in_ch=data["X_img"].shape[1], tab_dim=tab_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    n_tr = x_im_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            bx_im, by_im = augment_batch(x_im_tr[bi], y_im_tr[bi])
            pred_sc, pred_im = model(bx_im, x_tab_tr[bi])
            loss_sc = F.smooth_l1_loss(pred_sc, y_sc_tr[bi], beta=0.08)
            px_w = 1.0 + 3.0 * (by_im > 0.15).float()
            loss_im = (px_w * F.smooth_l1_loss(pred_im, by_im, beta=0.05, reduction="none")).mean()
            loss = 3.5 * loss_sc + 0.6 * loss_im
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp_sc, _ = model(x_im_va, x_tab_va)
            vloss = float(F.l1_loss(vp_sc, y_sc_va).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp_sc, vp_im = model(x_im_va, x_tab_va)
        va_sc = vp_sc.cpu().numpy() * y_sd + y_mu
        va_im = vp_im.cpu().numpy()
    return model, {"tab_mu": tab_mu, "tab_sd": tab_sd, "y_mu": y_mu, "y_sd": y_sd}, va_sc, va_im


def eval_metrics(
    yt_sc: np.ndarray,
    yp_sc: np.ndarray,
    mask: np.ndarray,
    yt_im: np.ndarray | None = None,
    yp_im: np.ndarray | None = None,
    yp_sd: np.ndarray | None = None,
) -> Dict[str, object]:
    yt, yp = yt_sc[mask], yp_sc[mask]
    names = ["T_top9_roi", "T_p95_roi", "T_hot_mean"]
    out: Dict[str, object] = {"n_frames": int(mask.sum())}
    for j, name in enumerate(names):
        e = np.abs(yp[:, j] - yt[:, j])
        r2 = float(1.0 - np.sum((yp[:, j] - yt[:, j]) ** 2) / np.sum((yt[:, j] - np.mean(yt[:, j])) ** 2))
        out[f"{name}_MAE_C"] = round(float(np.mean(e)), 3)
        out[f"{name}_med_C"] = round(float(np.median(e)), 3)
        out[f"{name}_RMSE_C"] = round(float(np.sqrt(np.mean(e ** 2))), 3)
        out[f"{name}_R2"] = round(r2, 4)
        out[f"{name}_pct_le_0.5C"] = round(float(100.0 * np.mean(e <= 0.5)), 1)
        out[f"{name}_pct_le_1.0C"] = round(float(100.0 * np.mean(e <= 1.0)), 1)
        out[f"{name}_pct_le_2.0C"] = round(float(100.0 * np.mean(e <= 2.0)), 1)
        if yp_sd is not None:
            sd = np.maximum(yp_sd[mask, j], 1e-6)
            out[f"{name}_within_2sd_pct"] = round(float(100.0 * np.mean(e <= 2.0 * sd)), 1)
    if yt_im is not None and yp_im is not None:
        im_err = np.abs(yp_im[mask] - yt_im[mask]) * 100.0
        hot_px = yt_im[mask] > 0.15
        out["img2d_all_px_MAE_C"] = round(float(np.mean(im_err)), 3)
        out["img2d_specimen_px_MAE_C"] = round(float(np.mean(im_err[hot_px])), 3) if hot_px.any() else None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--mlp-epochs", type=int, default=260)
    parser.add_argument("--cnn-epochs", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = build_samples(args.dataset)
    split = json.loads(args.split.read_text())
    control_names = set(split["control_specimens"])
    snames = data["specimen_names"]
    is_control = np.array([str(snames[i]) in control_names for i in data["specimen_idx"]], dtype=bool)
    is_train = ~is_control

    tr_sids = np.unique(data["specimen_idx"][is_train])
    ctrl_sids = np.unique(data["specimen_idx"][is_control])
    print(f"Training pool: {len(tr_sids)} specimens ({int(is_train.sum())} transitions)")
    print(f"Locked Control Set (UNTOUCHED): {len(ctrl_sids)} specimens ({int(is_control.sum())} transitions)")

    # Internal 5-fold specimen-disjoint CV strictly inside the 59 training specimens
    fold_groups = [tr_sids[f :: args.cv_folds] for f in range(args.cv_folds)]

    # --- 1. Ridge Linear baseline (fitted strictly on training pool) ---
    tab_tr_all = data["X_tab"][is_train]
    t_mu, t_sd = tab_tr_all.mean(axis=0, keepdims=True), np.maximum(tab_tr_all.std(axis=0, keepdims=True), 1e-4)
    ridge = Ridge(alpha=5.0).fit((tab_tr_all - t_mu) / t_sd, data["y_sc"][is_train])
    ctrl_ridge_known = ridge.predict((data["X_tab"][is_control] - t_mu) / t_sd)
    ctrl_ridge_blind = ridge.predict((make_blind_tab(data["X_tab"][is_control], 160.0) - t_mu) / t_sd)

    # --- 2. PyTorch ThermalResMLP 5-fold ensemble ---
    t0 = time.time()
    oof_mlp = np.zeros_like(data["y_sc"])
    mlp_models, mlp_norms = [], []
    for fi, val_sids in enumerate(fold_groups):
        va_m = is_train & np.isin(data["specimen_idx"], val_sids)
        tr_m = is_train & ~va_m
        m, norm, vp = train_resmlp_fold(data, tr_m, va_m, device, epochs=args.mlp_epochs, seed=args.seed + fi)
        oof_mlp[va_m] = vp
        mlp_models.append(m)
        mlp_norms.append(norm)
        s_va = va_m & (data["cap_dt_next"] >= 145.0)
        print(f"  [ResMLP] Fold {fi+1}/{args.cv_folds}: val settled T_top9={np.mean(np.abs(oof_mlp[s_va,0]-data['y_sc'][s_va,0])):.2f}C | T_hot_mean={np.mean(np.abs(oof_mlp[s_va,2]-data['y_sc'][s_va,2])):.2f}C")
    t_mlp = time.time() - t0
    print(f"Finished ThermalResMLP 5-fold ensemble in {t_mlp:.1f}s")

    # --- 3. PyTorch Thermal2DFiLMCNN 5-fold ensemble ---
    t1 = time.time()
    oof_cnn_sc = np.zeros_like(data["y_sc"])
    oof_cnn_im = np.zeros_like(data["y_img"])
    cnn_models, cnn_norms = [], []
    for fi, val_sids in enumerate(fold_groups):
        va_m = is_train & np.isin(data["specimen_idx"], val_sids)
        tr_m = is_train & ~va_m
        m, norm, vsc, vim = train_cnn_fold(data, tr_m, va_m, device, epochs=args.cnn_epochs, seed=args.seed + 100 + fi)
        oof_cnn_sc[va_m] = vsc
        oof_cnn_im[va_m] = vim
        cnn_models.append(m)
        cnn_norms.append(norm)
        s_va = va_m & (data["cap_dt_next"] >= 145.0)
        print(
            f"  [2DCNN ] Fold {fi+1}/{args.cv_folds}: val settled T_top9={np.mean(np.abs(oof_cnn_sc[s_va,0]-data['y_sc'][s_va,0])):.2f}C | "
            f"T_hot_mean={np.mean(np.abs(oof_cnn_sc[s_va,2]-data['y_sc'][s_va,2])):.2f}C | "
            f"2D_img={np.mean(np.abs(oof_cnn_im[s_va]-data['y_img'][s_va])*100):.2f}C"
        )
    t_cnn = time.time() - t1
    print(f"Finished Thermal2DFiLMCNN 5-fold ensemble in {t_cnn:.1f}s")

    # Learn optimal blend weight w_cnn in [0, 1] STRICTLY on internal 59-specimen OOF (never touching control!)
    best_w = np.zeros(3, dtype=np.float32)
    for j in range(3):
        grid = np.linspace(0.0, 1.0, 41)
        errs = [
            float(np.mean(np.abs((w * oof_cnn_sc[is_train, j] + (1 - w) * oof_mlp[is_train, j]) - data["y_sc"][is_train, j])))
            for w in grid
        ]
        best_w[j] = float(grid[int(np.argmin(errs))])
    print(f"Internal-OOF optimal blend weight for 2D CNN [T_top9, T_p95, T_hot_mean]: {best_w.round(2).tolist()}")

    # --- 4. Predict ONCE on the untouched Control Set using the 5-fold ensembles ---
    def predict_mlp_ens(X_tab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds = []
        for m, norm in zip(mlp_models, mlp_norms):
            xn = ((X_tab - norm["tab_mu"]) / norm["tab_sd"]).astype(np.float32)
            with torch.no_grad():
                p = m(torch.from_numpy(xn).to(device)).cpu().numpy() * norm["y_sd"] + norm["y_mu"]
            preds.append(p)
        arr = np.stack(preds, axis=0)
        return arr.mean(axis=0), arr.std(axis=0)

    def predict_cnn_ens(X_img: np.ndarray, X_tab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_scs, p_ims = [], []
        xi_g = torch.from_numpy(X_img).to(device)
        for m, norm in zip(cnn_models, cnn_norms):
            xn = ((X_tab - norm["tab_mu"]) / norm["tab_sd"]).astype(np.float32)
            with torch.no_grad():
                psc, pim = m(xi_g, torch.from_numpy(xn).to(device))
                p_scs.append(psc.cpu().numpy() * norm["y_sd"] + norm["y_mu"])
                p_ims.append(pim.cpu().numpy())
        arr_sc = np.stack(p_scs, axis=0)
        arr_im = np.stack(p_ims, axis=0)
        return arr_sc.mean(axis=0), arr_sc.std(axis=0), arr_im.mean(axis=0)

    ctrl_img = data["X_img"][is_control]
    ctrl_tab_known = data["X_tab"][is_control]
    ctrl_tab_blind = make_blind_tab(ctrl_tab_known, 160.0)
    ctrl_yt_sc = data["y_sc"][is_control]
    ctrl_yt_im = data["y_img"][is_control]
    ctrl_prev_sc = data["prev_sc"][is_control]
    ctrl_dt = data["cap_dt_next"][is_control]

    ctrl_mlp_k, ctrl_mlp_sd_k = predict_mlp_ens(ctrl_tab_known)
    ctrl_mlp_b, _ = predict_mlp_ens(ctrl_tab_blind)

    ctrl_cnn_k, ctrl_cnn_sd_k, ctrl_cnn_im_k = predict_cnn_ens(ctrl_img, ctrl_tab_known)
    ctrl_cnn_b, _, ctrl_cnn_im_b = predict_cnn_ens(ctrl_img, ctrl_tab_blind)

    ctrl_hyb_k = best_w[None, :] * ctrl_cnn_k + (1.0 - best_w[None, :]) * ctrl_mlp_k
    ctrl_hyb_b = best_w[None, :] * ctrl_cnn_b + (1.0 - best_w[None, :]) * ctrl_mlp_b
    ctrl_hyb_sd_k = np.sqrt((best_w[None, :] * ctrl_cnn_sd_k) ** 2 + ((1.0 - best_w[None, :]) * ctrl_mlp_sd_k) ** 2)

    m_all = np.ones(len(ctrl_yt_sc), dtype=bool)
    m_set145 = ctrl_dt >= 145.0
    m_set155 = ctrl_dt >= 155.0

    results_known = {
        "Persistence": eval_metrics(ctrl_yt_sc, ctrl_prev_sc, m_set145),
        "Ridge Linear (+cap_dt)": eval_metrics(ctrl_yt_sc, ctrl_ridge_known, m_set145),
        "PyTorch ResMLP (5-ens)": eval_metrics(ctrl_yt_sc, ctrl_mlp_k, m_set145, yp_sd=ctrl_mlp_sd_k),
        "PyTorch 2D FiLM-CNN (5-ens)": eval_metrics(ctrl_yt_sc, ctrl_cnn_k, m_set145, ctrl_yt_im, ctrl_cnn_im_k, ctrl_cnn_sd_k),
        "PyTorch Hybrid Ensemble": eval_metrics(ctrl_yt_sc, ctrl_hyb_k, m_set145, ctrl_yt_im, ctrl_cnn_im_k, ctrl_hyb_sd_k),
    }
    results_allframes = {
        "Ridge Linear (+cap_dt)": eval_metrics(ctrl_yt_sc, ctrl_ridge_known, m_all),
        "PyTorch ResMLP (5-ens)": eval_metrics(ctrl_yt_sc, ctrl_mlp_k, m_all),
        "PyTorch 2D FiLM-CNN (5-ens)": eval_metrics(ctrl_yt_sc, ctrl_cnn_k, m_all, ctrl_yt_im, ctrl_cnn_im_k),
        "PyTorch Hybrid Ensemble": eval_metrics(ctrl_yt_sc, ctrl_hyb_k, m_all, ctrl_yt_im, ctrl_cnn_im_k),
    }
    results_blind155 = {
        "Persistence": eval_metrics(ctrl_yt_sc, ctrl_prev_sc, m_set155),
        "Ridge Linear (blind 160ms)": eval_metrics(ctrl_yt_sc, ctrl_ridge_blind, m_set155),
        "PyTorch ResMLP (blind 160ms)": eval_metrics(ctrl_yt_sc, ctrl_mlp_b, m_set155),
        "PyTorch 2D FiLM-CNN (blind 160ms)": eval_metrics(ctrl_yt_sc, ctrl_cnn_b, m_set155, ctrl_yt_im, ctrl_cnn_im_b),
        "PyTorch Hybrid (blind 160ms)": eval_metrics(ctrl_yt_sc, ctrl_hyb_b, m_set155, ctrl_yt_im, ctrl_cnn_im_b),
    }

    # Per-specimen Control Set breakdown
    ctrl_sidx_arr = data["specimen_idx"][is_control]
    per_control_spec = []
    for si in ctrl_sids:
        sm = (ctrl_sidx_arr == si) & m_set145
        sname = str(snames[si])
        per_control_spec.append(
            {
                "specimen_id": sname,
                "n_settled": int(sm.sum()),
                "ridge_T_top9_MAE": round(float(np.mean(np.abs(ctrl_ridge_known[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "mlp_T_top9_MAE": round(float(np.mean(np.abs(ctrl_mlp_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "cnn_T_top9_MAE": round(float(np.mean(np.abs(ctrl_cnn_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "hybrid_T_top9_MAE": round(float(np.mean(np.abs(ctrl_hyb_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "hybrid_T_hot_MAE": round(float(np.mean(np.abs(ctrl_hyb_k[sm, 2] - ctrl_yt_sc[sm, 2]))), 3),
                "cnn_2d_img_MAE": round(float(np.mean(np.abs(ctrl_cnn_im_k[sm] - ctrl_yt_im[sm]) * 100.0)), 3),
            }
        )

    # Save checkpoints & full evaluation report
    torch.save(
        {
            "models": [m.state_dict() for m in mlp_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in mlp_norms],
            "tab_dim": int(data["X_tab"].shape[1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_resmlp_ensemble.pt",
    )
    torch.save(
        {
            "models": [m.state_dict() for m in cnn_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in cnn_norms],
            "in_ch": int(data["X_img"].shape[1]),
            "tab_dim": int(data["X_tab"].shape[1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_2dcnn_ensemble.pt",
    )

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_time_mlp_s": round(t_mlp, 2),
        "train_time_cnn_s": round(t_cnn, 2),
        "n_train_specimens": int(len(tr_sids)),
        "n_control_specimens": int(len(ctrl_sids)),
        "control_specimens": [str(snames[i]) for i in ctrl_sids],
        "oof_blend_w_cnn": best_w.round(4).tolist(),
        "internal_5fold_oof_settled": {
            "ResMLP": eval_metrics(data["y_sc"], oof_mlp, is_train & (data["cap_dt_next"] >= 145.0)),
            "2D_CNN": eval_metrics(data["y_sc"], oof_cnn_sc, is_train & (data["cap_dt_next"] >= 145.0), data["y_img"], oof_cnn_im),
        },
        "control_set_settled_known_dt": results_known,
        "control_set_all_frames_known_dt": results_allframes,
        "control_set_fully_settled_blind_160ms": results_blind155,
        "per_control_specimen": per_control_spec,
    }
    (args.output_dir / "lenovo_control_eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "lenovo_control_predictions.npz",
        y_true_sc=ctrl_yt_sc,
        y_true_im=ctrl_yt_im,
        pred_ridge_k=ctrl_ridge_known,
        pred_mlp_k=ctrl_mlp_k,
        pred_cnn_k=ctrl_cnn_k,
        pred_hyb_k=ctrl_hyb_k,
        pred_hyb_sd_k=ctrl_hyb_sd_k,
        pred_cnn_im_k=ctrl_cnn_im_k,
        pred_hyb_b=ctrl_hyb_b,
        specimen_idx=ctrl_sidx_arr,
        specimen_names=snames,
        cap_dt_next=ctrl_dt,
        z_next=data["z_next"][is_control],
        layer_next=data["layer_next"][is_control],
        bg_next=data["bg_next"][is_control],
    )

    print("\n=== UNTOUCHED 7-SPECIMEN CONTROL SET — SETTLED >=145ms (cap_dt_next known) ===")
    for name, r in results_known.items():
        img_s = f" | 2D_img={r['img2d_all_px_MAE_C']:.2f}C (spec={r['img2d_specimen_px_MAE_C']:.2f}C)" if "img2d_all_px_MAE_C" in r else ""
        print(
            f"  {name:28s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (<=0.5C:{r['T_top9_roi_pct_le_0.5C']:4.1f}%, <=1C:{r['T_top9_roi_pct_le_1.0C']:4.1f}%, R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (<=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, <=1C:{r['T_hot_mean_pct_le_1.0C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f}){img_s}"
        )

    print("\n=== UNTOUCHED 7-SPECIMEN CONTROL SET — ALL FRAMES (n=434, cap_dt_next known) ===")
    for name, r in results_allframes.items():
        print(
            f"  {name:28s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (<=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, <=1C:{r['T_hot_mean_pct_le_1.0C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f})"
        )

    print("\n=== PER-SPECIMEN CONTROL SET BREAKDOWN (settled >=145ms) ===")
    for row in per_control_spec:
        print(
            f"  {row['specimen_id']} (n={row['n_settled']:2d}): Ridge={row['ridge_T_top9_MAE']:.2f}C | "
            f"ResMLP={row['mlp_T_top9_MAE']:.2f}C | 2DCNN={row['cnn_T_top9_MAE']:.2f}C | "
            f"Hybrid T_top9={row['hybrid_T_top9_MAE']:.2f}C | Hybrid T_hot={row['hybrid_T_hot_MAE']:.2f}C | 2D_img={row['cnn_2d_img_MAE']:.2f}C"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
