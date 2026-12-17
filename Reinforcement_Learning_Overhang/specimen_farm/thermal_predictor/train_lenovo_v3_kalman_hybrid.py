#!/usr/bin/env python3
"""V3 Lenovo RTX 4070 Thermal Predictor: Shuffled Local-Window + Kalman Prefix Anchor + Exact MI48 Physics Feature.

Built directly on what V1 & V2 experiments proved on internal 5-fold CV:
  - Keeps V1's winning shuffled local-transition + direct linear skip regime (~3,500+ samples/fold,
    avoiding the 47-sequence overfitting seen in V2-SeqGRU).
  - Expands local window from W=3 to W=5 captures (10 layers).
  - Adds strictly causal Kalman-style specimen-prefix features (last settled frame value, age since
    last settled frame, running prefix settled mean & excess) so the model never loses a specimen's
    individual thermal offset even across bursts of short-cap_dt frames.
  - Injects the exact first-principles MI48 settling basis s(cap_dt_next) * dT_last_settled directly
    into both the linear skip and deep residual heads, plus 2D radial heat-spread & cooling-asymmetry features.
  - Trains a 10-model (5 folds x 2 seeds) V3-PhysicsResMLP ensemble + 5-fold V3-2DFiLMCNN ensemble,
    and evaluates ONCE on the exact same untouched 7-specimen Control Set.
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

WINDOW = 5
CROP_H, CROP_W = 36, 28
SETTLED_DT_MS = 145.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mi48_settling_basis(dt_ms: np.ndarray | float, tau: float = 113.68, p: float = 3.51) -> np.ndarray:
    """Analytical MI48 f1=85 settling fraction normalized to 1.0 at 165 ms."""
    x = np.maximum(0.0, np.asarray(dt_ms, dtype=np.float32)) / tau
    s = 1.0 - np.exp(-(x ** p))
    s_ref = 1.0 - np.exp(-((165.0 / tau) ** p))
    return np.clip(s / s_ref, 0.25, 1.05).astype(np.float32)


def extract_radial_features(crops: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Per-frame 2D radial thermal profile + cooling asymmetry (N, 15)."""
    N = len(crops)
    diff = crops - bg[:, None, None]
    rr, cc = np.meshgrid(np.arange(CROP_H, dtype=np.float32), np.arange(CROP_W, dtype=np.float32), indexing="ij")
    out = np.zeros((N, 15), dtype=np.float32)
    flat = diff.reshape(N, -1)
    p99 = np.percentile(flat, 99, axis=1)
    p95 = np.percentile(flat, 95, axis=1)
    p90 = np.percentile(flat, 90, axis=1)
    p75 = np.percentile(flat, 75, axis=1)
    std_all = np.std(flat, axis=1)
    area15 = (flat > 15.0).sum(axis=1) / 500.0
    area40 = (flat > 40.0).sum(axis=1) / 200.0

    for i in range(N):
        im = diff[i]
        pr, pc = divmod(int(np.argmax(im)), CROP_W)
        dist = np.sqrt((rr - pr) ** 2 + (cc - pc) ** 2)
        r0 = float(im[dist < 2.0].mean())
        r1 = float(im[(dist >= 2.0) & (dist < 4.5)].mean())
        r2 = float(im[(dist >= 4.5) & (dist < 8.0)].mean())
        r3 = float(im[(dist >= 8.0) & (dist < 12.0)].mean())
        up = float(im[max(0, pr - 5) : pr, max(0, pc - 3) : min(CROP_W, pc + 4)].mean()) if pr > 0 else 0.0
        dn = float(im[pr + 1 : min(CROP_H, pr + 6), max(0, pc - 3) : min(CROP_W, pc + 4)].mean()) if pr < CROP_H - 1 else 0.0
        lf = float(im[max(0, pr - 3) : min(CROP_H, pr + 4), max(0, pc - 5) : pc].mean()) if pc > 0 else 0.0
        rt = float(im[max(0, pr - 3) : min(CROP_H, pr + 4), pc + 1 : min(CROP_W, pc + 6)].mean()) if pc < CROP_W - 1 else 0.0
        out[i] = [
            p99[i] / 100.0, p95[i] / 100.0, p90[i] / 100.0, p75[i] / 100.0,
            std_all[i] / 30.0, area15[i], area40[i],
            r0 / 100.0, r1 / 100.0, r2 / 100.0, r3 / 100.0,
            (up - dn) / 40.0, (lf - rt) / 40.0,
            (pr - 22.0) / 10.0, (pc - 14.0) / 10.0,
        ]
    return out


def build_samples(npz_path: Path) -> Dict[str, np.ndarray]:
    """Build local W=5 samples (starting at k>=2 so exact same 441/164 control frames as V1!)."""
    d = np.load(npz_path, allow_pickle=False)
    crops = d["crops"].astype(np.float32)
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

    rad = extract_radial_features(crops, bg)
    s_basis_all = mi48_settling_basis(cap_dt)

    # Analytical physics-debiased estimate per frame (clamped cleanly for front-edge slots)
    t9_deb = bg + (t_top9 - bg) / np.maximum(s_basis_all, 0.45)
    tp95_deb = bg + (t_p95 - bg) / np.maximum(s_basis_all, 0.45)
    thot_deb = bg + (t_hot - bg) / np.maximum(s_basis_all, 0.45)

    rr = np.linspace(-1.0, 1.0, CROP_H, dtype=np.float32)[:, None]
    cc = np.linspace(-1.0, 1.0, CROP_W, dtype=np.float32)[None, :]
    coord_r = np.broadcast_to(rr, (CROP_H, CROP_W))
    coord_c = np.broadcast_to(cc, (CROP_H, CROP_W))

    X_img_list, X_tab_list, y_sc_list, y_img_list = [], [], [], []
    meta_sidx, meta_dt_next, meta_bg_next, meta_z_next, meta_layer_next = [], [], [], [], []
    phys_anchor_list = []

    for s_i in np.unique(sidx):
        idx = np.where(sidx == s_i)[0]
        idx = idx[np.argsort(layer[idx])]

        # Strictly causal running Kalman-style state across the specimen prefix 0..k
        last_set_t9, last_set_p95, last_set_hot = float(t9_deb[idx[0]]), float(tp95_deb[idx[0]]), float(thot_deb[idx[0]])
        last_set_k = 0
        ewma_t9, ewma_p95, ewma_hot = last_set_t9, last_set_p95, last_set_hot
        settled_t9_hist: List[float] = []
        settled_hot_hist: List[float] = []

        for pos in range(len(idx) - 1):
            ic = idx[pos]
            inxt = idx[pos + 1]

            # Update causal specimen state using ONLY frame `pos` (<= k)
            s_w = float(s_basis_all[ic])
            if cap_dt[ic] >= SETTLED_DT_MS:
                last_set_t9 = float(t_top9[ic])
                last_set_p95 = float(t_p95[ic])
                last_set_hot = float(t_hot[ic])
                last_set_k = pos
                settled_t9_hist.append(last_set_t9)
                settled_hot_hist.append(last_set_hot)
                alpha = 0.78
            else:
                alpha = 0.20 * (s_w ** 2)
            ewma_t9 = alpha * float(t9_deb[ic]) + (1.0 - alpha) * ewma_t9
            ewma_p95 = alpha * float(tp95_deb[ic]) + (1.0 - alpha) * ewma_p95
            ewma_hot = alpha * float(thot_deb[ic]) + (1.0 - alpha) * ewma_hot

            # Start emitting at pos >= 2 to match V1's exact 441 / 164 control frames
            if pos < 2 or (layer[inxt] - layer[ic] != 2):
                continue

            # Local window of W=5 frames (pad left by repeating idx[0] for pos=2,3)
            win_idx = [idx[max(0, pos - WINDOW + 1 + w_i)] for w_i in range(WINDOW)]
            # 2D image stack: last 3 crops + last settled crop + spatial delta + 2 CoordConv = 7 channels
            i_last3 = win_idx[-3:]
            i_last_set = idx[last_set_k]
            d_last3 = np.stack([(crops[j] - bg[j]) / 100.0 for j in i_last3], axis=0)
            d_set = ((crops[i_last_set] - bg[i_last_set]) / 100.0)[None, :, :]
            diff_last = (((crops[ic] - bg[ic]) - (crops[win_idx[-2]] - bg[win_idx[-2]])) / 50.0)[None, :, :]
            img_stack = np.concatenate(
                [d_last3, d_set, diff_last, coord_r[None, :, :], coord_c[None, :, :]],
                axis=0,
            ).astype(np.float32)

            noz_s = (float(noz[ic]) - 260.0) / 10.0
            fan_s = (float(fan[ic]) - 10.0) / 5.0
            flow_s = (float(flow[ic]) - 1.0) / 0.05
            bed_s = (float(bed[ic]) - 100.0) / 10.0
            sx_s = (float(slot_x[ic]) - 125.0) / 60.0
            sy_s = (float(slot_y[ic]) - 90.0) / 50.0
            zn = (float(z[inxt]) - 31.6) / 13.0
            lt_c = float(np.clip(lt[ic], 0.5, 15.0))
            lt_n = float(np.clip(lt[inxt], 0.5, 15.0))
            dt_win = [(float(cap_dt[j]) - 135.0) / 30.0 for j in win_idx]
            dt_next_s = (float(cap_dt[inxt]) - 135.0) / 30.0
            s_next = float(s_basis_all[inxt])

            # First-principles physics anchor for next capture [T_top9, T_p95, T_hot_mean]
            # using causal EWMA settled estimate * analytical MI48 settling factor
            bg_c = float(bg[ic])
            phys_t9 = bg_c + (ewma_t9 - bg_c) * s_next
            phys_p95 = bg_c + (ewma_p95 - bg_c) * s_next
            phys_hot = bg_c + (ewma_hot - bg_c) * s_next
            # Also anchor from most recent truly settled frame
            phys_ls_t9 = bg_c + (last_set_t9 - bg_c) * s_next
            phys_ls_hot = bg_c + (last_set_hot - bg_c) * s_next

            prefix_mean_t9 = float(np.mean(settled_t9_hist)) if settled_t9_hist else ewma_t9
            prefix_mean_hot = float(np.mean(settled_hot_hist)) if settled_hot_hist else ewma_hot
            age_set = float(pos - last_set_k) / 10.0

            tab = np.concatenate(
                [
                    np.array(
                        [
                            # Controls + nonlinear & interaction terms (8)
                            noz_s, fan_s, fan_s ** 2, flow_s, bed_s,
                            noz_s * fan_s, noz_s * flow_s, fan_s * flow_s,
                            # Slot, height, measured layer time & slope (10)
                            sx_s, sy_s, zn, zn ** 2,
                            lt_c - 3.0, (1.0 / lt_c) - (1.0 / 3.0),
                            lt_n - 3.0, (1.0 / lt_n) - (1.0 / 3.0),
                            (lt_n - lt_c), (bg_c - 90.0) / 10.0,
                            # W=5 local history of key temperatures & settling (30)
                            *[(float(t_top9[j]) - 150.0) / 40.0 for j in win_idx],
                            *[(float(t_p95[j]) - 135.0) / 35.0 for j in win_idx],
                            *[(float(t_hot[j]) - 120.0) / 30.0 for j in win_idx],
                            *[(float(t_max[j]) - 150.0) / 40.0 for j in win_idx],
                            *[(float(t_top25[j]) - 145.0) / 40.0 for j in win_idx],
                            *dt_win,
                            # Causal Kalman specimen-prefix anchors (10)
                            (ewma_t9 - 150.0) / 40.0,
                            (ewma_p95 - 135.0) / 35.0,
                            (ewma_hot - 120.0) / 30.0,
                            (last_set_t9 - 150.0) / 40.0,
                            (last_set_p95 - 135.0) / 35.0,
                            (last_set_hot - 120.0) / 30.0,
                            (prefix_mean_t9 - 150.0) / 40.0,
                            (prefix_mean_hot - 120.0) / 30.0,
                            age_set,
                            float(len(settled_t9_hist)) / 30.0,
                        ],
                        dtype=np.float32,
                    ),
                    # Rich 2D radial thermal features for current frame & last settled frame (30)
                    rad[ic],
                    rad[i_last_set],
                    # LAST 9 FEATURES: cap_dt_next + exact multiplicative physics predictors
                    np.array(
                        [
                            dt_next_s,
                            dt_next_s ** 2,
                            s_next,
                            dt_next_s * sy_s,
                            (phys_t9 - 150.0) / 40.0,
                            (phys_p95 - 135.0) / 35.0,
                            (phys_hot - 120.0) / 30.0,
                            (phys_ls_t9 - 150.0) / 40.0,
                            (phys_ls_hot - 120.0) / 30.0,
                        ],
                        dtype=np.float32,
                    ),
                ]
            )

            y_sc = np.array([float(t_top9[inxt]), float(t_p95[inxt]), float(t_hot[inxt])], dtype=np.float32)
            y_im = ((crops[inxt] - bg[inxt]) / 100.0).astype(np.float32)

            X_img_list.append(img_stack)
            X_tab_list.append(tab)
            y_sc_list.append(y_sc)
            y_img_list.append(y_im)
            phys_anchor_list.append([phys_t9, phys_p95, phys_hot])
            meta_sidx.append(int(s_i))
            meta_dt_next.append(float(cap_dt[inxt]))
            meta_bg_next.append(float(bg[inxt]))
            meta_z_next.append(float(z[inxt]))
            meta_layer_next.append(int(layer[inxt]))

    return {
        "X_img": np.stack(X_img_list, axis=0),
        "X_tab": np.stack(X_tab_list, axis=0),
        "y_sc": np.stack(y_sc_list, axis=0),
        "y_img": np.stack(y_img_list, axis=0),
        "phys_anchor": np.asarray(phys_anchor_list, dtype=np.float32),
        "specimen_idx": np.asarray(meta_sidx, dtype=np.int32),
        "specimen_names": snames,
        "cap_dt_next": np.asarray(meta_dt_next, dtype=np.float32),
        "bg_next": np.asarray(meta_bg_next, dtype=np.float32),
        "z_next": np.asarray(meta_z_next, dtype=np.float32),
        "layer_next": np.asarray(meta_layer_next, dtype=np.int32),
    }


def make_blind_tab(X_tab: np.ndarray, fixed_dt_ms: float = 160.0) -> Tuple[np.ndarray, np.ndarray]:
    """Replace the last 9 cap_dt_next features + physics anchors with a fixed settled capture wait."""
    out = X_tab.copy()
    dt_s = (fixed_dt_ms - 135.0) / 30.0
    s_fix = float(mi48_settling_basis(fixed_dt_ms))
    sy_s = out[:, 9]
    bg_c = out[:, 17] * 10.0 + 90.0
    ewma_t9 = out[:, 48] * 40.0 + 150.0
    ewma_p95 = out[:, 49] * 35.0 + 135.0
    ewma_hot = out[:, 50] * 30.0 + 120.0
    ls_t9 = out[:, 51] * 40.0 + 150.0
    ls_hot = out[:, 53] * 30.0 + 120.0

    p_t9 = bg_c + (ewma_t9 - bg_c) * s_fix
    p_p95 = bg_c + (ewma_p95 - bg_c) * s_fix
    p_hot = bg_c + (ewma_hot - bg_c) * s_fix
    pls_t9 = bg_c + (ls_t9 - bg_c) * s_fix
    pls_hot = bg_c + (ls_hot - bg_c) * s_fix

    out[:, -9] = dt_s
    out[:, -8] = dt_s ** 2
    out[:, -7] = s_fix
    out[:, -6] = dt_s * sy_s
    out[:, -5] = (p_t9 - 150.0) / 40.0
    out[:, -4] = (p_p95 - 135.0) / 35.0
    out[:, -3] = (p_hot - 120.0) / 30.0
    out[:, -2] = (pls_t9 - 150.0) / 40.0
    out[:, -1] = (pls_hot - 120.0) / 30.0
    return out, np.column_stack([p_t9, p_p95, p_hot]).astype(np.float32)


class ResBlockMLP(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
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


class V3PhysicsResMLP(nn.Module):
    """Predicts residual ΔT on top of the exact analytical MI48 physics anchor."""

    def __init__(self, tab_dim: int, hidden: int = 160) -> None:
        super().__init__()
        self.in_proj = nn.Linear(tab_dim, hidden)
        self.b1 = ResBlockMLP(hidden, dropout=0.15)
        self.b2 = ResBlockMLP(hidden, dropout=0.15)
        self.b3 = ResBlockMLP(hidden, dropout=0.15)
        self.out_head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.linear_skip = nn.Linear(tab_dim, 3)

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(self.in_proj(x_tab))))
        return self.out_head(h) + self.linear_skip(x_tab)


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.silu(h + self.skip(x))


class V3Physics2DFiLMCNN(nn.Module):
    """7-channel 2D Spatio-Temporal FiLM-ResNet predicting residual ΔT + next 36x28 thermal frame."""

    def __init__(self, in_ch: int, tab_dim: int) -> None:
        super().__init__()
        cond_dim = 128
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
            nn.Linear(64 * 2 + cond_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 3),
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
    parser.add_argument("--mlp-seeds", type=int, default=2)
    parser.add_argument("--mlp-epochs", type=int, default=240)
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
    print(f"V3 Training pool: {len(tr_sids)} specimens ({int(is_train.sum())} transitions, tab_dim={data['X_tab'].shape[1]})")
    print(f"Locked Control Set (UNTOUCHED): {len(ctrl_sids)} specimens ({int(is_control.sum())} transitions)")

    # Target = residual over analytical physics anchor!
    y_res = (data["y_sc"] - data["phys_anchor"]).astype(np.float32)
    fold_groups = [tr_sids[f :: args.cv_folds] for f in range(args.cv_folds)]

    # --- 1. Train V3-PhysicsResMLP (5 folds x 2 seeds = 10-model ensemble) ---
    t0 = time.time()
    oof_mlp = np.zeros_like(data["y_sc"])
    mlp_models, mlp_norms = [], []
    scale_t = torch.tensor([2.2, 2.2, 1.0], device=device)

    for fi, val_sids in enumerate(fold_groups):
        va_m = is_train & np.isin(data["specimen_idx"], val_sids)
        tr_m = is_train & ~va_m
        tab_tr, tab_va = data["X_tab"][tr_m], data["X_tab"][va_m]
        tab_mu = tab_tr.mean(axis=0, keepdims=True)
        tab_sd = np.maximum(tab_tr.std(axis=0, keepdims=True), 1e-4)
        yr_tr, yr_va = y_res[tr_m], y_res[va_m]
        yr_mu = yr_tr.mean(axis=0, keepdims=True)
        yr_sd = np.maximum(yr_tr.std(axis=0, keepdims=True), 1e-4)

        x_tr_g = torch.from_numpy(((tab_tr - tab_mu) / tab_sd).astype(np.float32)).to(device)
        y_tr_g = torch.from_numpy(((yr_tr - yr_mu) / yr_sd).astype(np.float32)).to(device)
        w_tr_g = torch.from_numpy(np.where(data["cap_dt_next"][tr_m] >= 145.0, 1.4, 1.0).astype(np.float32)).to(device)

        x_va_g = torch.from_numpy(((tab_va - tab_mu) / tab_sd).astype(np.float32)).to(device)
        y_va_true = torch.from_numpy(data["y_sc"][va_m]).to(device)
        p_va_anc = torch.from_numpy(data["phys_anchor"][va_m]).to(device)
        va_set_g = torch.from_numpy((data["cap_dt_next"][va_m] >= 145.0)).to(device)
        yr_sd_g = torch.from_numpy(yr_sd).to(device)
        yr_mu_g = torch.from_numpy(yr_mu).to(device)

        fold_preds = []
        for s_k in range(args.mlp_seeds):
            set_seed(args.seed + fi * 17 + s_k * 101)
            model = V3PhysicsResMLP(tab_dim=tab_tr.shape[1], hidden=160).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=8e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.mlp_epochs, eta_min=8e-5)

            best_score = float("inf")
            best_state = copy.deepcopy(model.state_dict())
            n_tr = x_tr_g.shape[0]
            for _ in range(args.mlp_epochs):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, 256):
                    bi = perm[st : st + 256]
                    pred = model(x_tr_g[bi])
                    per_s = F.smooth_l1_loss(pred, y_tr_g[bi], beta=0.08, reduction="none").mean(dim=-1)
                    loss = (per_s * w_tr_g[bi]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp_abs = p_va_anc + (model(x_va_g) * yr_sd_g + yr_mu_g)
                    ve = (vp_abs[va_set_g] - y_va_true[va_set_g]).abs() / scale_t
                    sc = float(ve.mean().item())
                    if sc < best_score:
                        best_score = sc
                        best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                vp = (p_va_anc + (model(x_va_g) * yr_sd_g + yr_mu_g)).cpu().numpy()
            fold_preds.append(vp)
            mlp_models.append(model)
            mlp_norms.append({"tab_mu": tab_mu, "tab_sd": tab_sd, "yr_mu": yr_mu, "yr_sd": yr_sd})

        oof_mlp[va_m] = np.mean(fold_preds, axis=0)
        s_va = va_m & (data["cap_dt_next"] >= 145.0)
        print(
            f"  [V3-ResMLP] Fold {fi+1}/{args.cv_folds}: val settled T_top9={np.mean(np.abs(oof_mlp[s_va,0]-data['y_sc'][s_va,0])):.2f}C | "
            f"T_hot={np.mean(np.abs(oof_mlp[s_va,2]-data['y_sc'][s_va,2])):.2f}C"
        )
    t_mlp = time.time() - t0
    print(f"Finished V3-PhysicsResMLP ({len(mlp_models)}-model ensemble) in {t_mlp:.1f}s")

    # --- 2. Train V3-Physics2DFiLMCNN (5-fold ensemble) ---
    t1 = time.time()
    oof_cnn = np.zeros_like(data["y_sc"])
    oof_cnn_im = np.zeros_like(data["y_img"])
    cnn_models, cnn_norms = [], []
    for fi, val_sids in enumerate(fold_groups):
        va_m = is_train & np.isin(data["specimen_idx"], val_sids)
        tr_m = is_train & ~va_m
        set_seed(args.seed + 500 + fi)
        tab_tr, tab_va = data["X_tab"][tr_m], data["X_tab"][va_m]
        tab_mu = tab_tr.mean(axis=0, keepdims=True)
        tab_sd = np.maximum(tab_tr.std(axis=0, keepdims=True), 1e-4)
        yr_tr = y_res[tr_m]
        yr_mu = yr_tr.mean(axis=0, keepdims=True)
        yr_sd = np.maximum(yr_tr.std(axis=0, keepdims=True), 1e-4)

        x_im_tr = torch.from_numpy(data["X_img"][tr_m]).to(device)
        x_tab_tr = torch.from_numpy(((tab_tr - tab_mu) / tab_sd).astype(np.float32)).to(device)
        y_sc_tr = torch.from_numpy(((yr_tr - yr_mu) / yr_sd).astype(np.float32)).to(device)
        y_im_tr = torch.from_numpy(data["y_img"][tr_m]).to(device)
        w_tr_g = torch.from_numpy(np.where(data["cap_dt_next"][tr_m] >= 145.0, 1.4, 1.0).astype(np.float32)).to(device)

        x_im_va = torch.from_numpy(data["X_img"][va_m]).to(device)
        x_tab_va = torch.from_numpy(((tab_va - tab_mu) / tab_sd).astype(np.float32)).to(device)
        y_va_true = torch.from_numpy(data["y_sc"][va_m]).to(device)
        p_va_anc = torch.from_numpy(data["phys_anchor"][va_m]).to(device)
        va_set_g = torch.from_numpy((data["cap_dt_next"][va_m] >= 145.0)).to(device)
        yr_sd_g = torch.from_numpy(yr_sd).to(device)
        yr_mu_g = torch.from_numpy(yr_mu).to(device)

        model = V3Physics2DFiLMCNN(in_ch=data["X_img"].shape[1], tab_dim=tab_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.cnn_epochs, eta_min=1e-4)

        best_score = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        n_tr = x_im_tr.shape[0]
        for _ in range(args.cnn_epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, 512):
                bi = perm[st : st + 512]
                bx_im, by_im = x_im_tr[bi], y_im_tr[bi]
                if np.random.random() < 0.5:
                    bx_im = torch.flip(bx_im, dims=[-1]).clone()
                    bx_im[:, 6] = -bx_im[:, 6]
                    by_im = torch.flip(by_im, dims=[-1])
                psc, pim = model(bx_im, x_tab_tr[bi])
                loss_sc = (F.smooth_l1_loss(psc, y_sc_tr[bi], beta=0.08, reduction="none").mean(dim=-1) * w_tr_g[bi]).mean()
                px_w = 1.0 + 3.0 * (by_im > 0.15).float()
                loss_im = (px_w * F.smooth_l1_loss(pim, by_im, beta=0.05, reduction="none")).mean()
                loss = 3.5 * loss_sc + 0.6 * loss_im
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp_sc, _ = model(x_im_va, x_tab_va)
                vp_abs = p_va_anc + (vp_sc * yr_sd_g + yr_mu_g)
                ve = (vp_abs[va_set_g] - y_va_true[va_set_g]).abs() / scale_t
                sc = float(ve.mean().item())
                if sc < best_score:
                    best_score = sc
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vp_sc, vp_im = model(x_im_va, x_tab_va)
            oof_cnn[va_m] = (p_va_anc + (vp_sc * yr_sd_g + yr_mu_g)).cpu().numpy()
            oof_cnn_im[va_m] = vp_im.cpu().numpy()
        cnn_models.append(model)
        cnn_norms.append({"tab_mu": tab_mu, "tab_sd": tab_sd, "yr_mu": yr_mu, "yr_sd": yr_sd})
        s_va = va_m & (data["cap_dt_next"] >= 145.0)
        print(
            f"  [V3-2DCNN ] Fold {fi+1}/{args.cv_folds}: val settled T_top9={np.mean(np.abs(oof_cnn[s_va,0]-data['y_sc'][s_va,0])):.2f}C | "
            f"T_hot={np.mean(np.abs(oof_cnn[s_va,2]-data['y_sc'][s_va,2])):.2f}C | "
            f"2D_img={np.mean(np.abs(oof_cnn_im[s_va]-data['y_img'][s_va])*100):.2f}C"
        )
    t_cnn = time.time() - t1
    print(f"Finished V3-Physics2DFiLMCNN (5-model ensemble) in {t_cnn:.1f}s")

    # Learn optimal blend weight STRICTLY on internal 59-specimen settled OOF
    s_oof = is_train & (data["cap_dt_next"] >= 145.0)
    best_w = np.zeros(3, dtype=np.float32)
    for j in range(3):
        grid = np.linspace(0.0, 1.0, 41)
        errs = [
            float(np.mean(np.abs((w * oof_cnn[s_oof, j] + (1 - w) * oof_mlp[s_oof, j]) - data["y_sc"][s_oof, j])))
            for w in grid
        ]
        best_w[j] = float(grid[int(np.argmin(errs))])
    print(f"Internal-OOF optimal V3 blend weight for 2DCNN [T_top9, T_p95, T_hot_mean]: {best_w.round(2).tolist()}")

    # --- 3. Evaluate ONCE on the untouched 7-specimen Control Set ---
    ctrl_img = data["X_img"][is_control]
    ctrl_tab_k = data["X_tab"][is_control]
    ctrl_anc_k = data["phys_anchor"][is_control]
    ctrl_tab_b, ctrl_anc_b = make_blind_tab(ctrl_tab_k, 160.0)
    ctrl_yt_sc = data["y_sc"][is_control]
    ctrl_yt_im = data["y_img"][is_control]
    ctrl_dt = data["cap_dt_next"][is_control]

    def pred_mlp(tab: np.ndarray, anc: np.ndarray):
        ps = []
        for m, n in zip(mlp_models, mlp_norms):
            xn = ((tab - n["tab_mu"]) / n["tab_sd"]).astype(np.float32)
            with torch.no_grad():
                r = m(torch.from_numpy(xn).to(device)).cpu().numpy() * n["yr_sd"] + n["yr_mu"]
            ps.append(anc + r)
        arr = np.stack(ps, axis=0)
        return arr.mean(0), arr.std(0)

    def pred_cnn(img: np.ndarray, tab: np.ndarray, anc: np.ndarray):
        ps, pims = [], []
        xi = torch.from_numpy(img).to(device)
        for m, n in zip(cnn_models, cnn_norms):
            xn = ((tab - n["tab_mu"]) / n["tab_sd"]).astype(np.float32)
            with torch.no_grad():
                r, pim = m(xi, torch.from_numpy(xn).to(device))
                ps.append(anc + r.cpu().numpy() * n["yr_sd"] + n["yr_mu"])
                pims.append(pim.cpu().numpy())
        arr = np.stack(ps, axis=0)
        return arr.mean(0), arr.std(0), np.mean(pims, axis=0)

    c_mlp_k, c_mlp_sd = pred_mlp(ctrl_tab_k, ctrl_anc_k)
    c_mlp_b, _ = pred_mlp(ctrl_tab_b, ctrl_anc_b)
    c_cnn_k, c_cnn_sd, c_cnn_im_k = pred_cnn(ctrl_img, ctrl_tab_k, ctrl_anc_k)
    c_cnn_b, _, c_cnn_im_b = pred_cnn(ctrl_img, ctrl_tab_b, ctrl_anc_b)

    w = best_w[None, :]
    c_hyb_k = w * c_cnn_k + (1 - w) * c_mlp_k
    c_hyb_b = w * c_cnn_b + (1 - w) * c_mlp_b
    c_hyb_sd = np.sqrt((w * c_cnn_sd) ** 2 + ((1 - w) * c_mlp_sd) ** 2)

    m_all = np.ones(len(ctrl_yt_sc), dtype=bool)
    m_set145 = ctrl_dt >= 145.0
    m_set155 = ctrl_dt >= 155.0

    res_known_145 = {
        "V3 PhysicsResMLP (10-ens)": eval_metrics(ctrl_yt_sc, c_mlp_k, m_set145, yp_sd=c_mlp_sd),
        "V3 Physics2DFiLMCNN (5-ens)": eval_metrics(ctrl_yt_sc, c_cnn_k, m_set145, ctrl_yt_im, c_cnn_im_k, c_cnn_sd),
        "V3 Hybrid Physics Ensemble": eval_metrics(ctrl_yt_sc, c_hyb_k, m_set145, ctrl_yt_im, c_cnn_im_k, c_hyb_sd),
    }
    res_known_all = {
        "V3 PhysicsResMLP (10-ens)": eval_metrics(ctrl_yt_sc, c_mlp_k, m_all),
        "V3 Physics2DFiLMCNN (5-ens)": eval_metrics(ctrl_yt_sc, c_cnn_k, m_all, ctrl_yt_im, c_cnn_im_k),
        "V3 Hybrid Physics Ensemble": eval_metrics(ctrl_yt_sc, c_hyb_k, m_all, ctrl_yt_im, c_cnn_im_k),
    }
    res_blind_155 = {
        "V3 PhysicsResMLP (blind 160ms)": eval_metrics(ctrl_yt_sc, c_mlp_b, m_set155),
        "V3 Physics2DFiLMCNN (blind 160ms)": eval_metrics(ctrl_yt_sc, c_cnn_b, m_set155, ctrl_yt_im, c_cnn_im_b),
        "V3 Hybrid (blind 160ms)": eval_metrics(ctrl_yt_sc, c_hyb_b, m_set155, ctrl_yt_im, c_cnn_im_b),
    }

    ctrl_sidx = data["specimen_idx"][is_control]
    per_ctrl = []
    for si in ctrl_sids:
        sm = (ctrl_sidx == si) & m_set145
        per_ctrl.append(
            {
                "specimen_id": str(snames[si]),
                "n_settled": int(sm.sum()),
                "v3_mlp_T_top9_MAE": round(float(np.mean(np.abs(c_mlp_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "v3_cnn_T_top9_MAE": round(float(np.mean(np.abs(c_cnn_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "v3_hyb_T_top9_MAE": round(float(np.mean(np.abs(c_hyb_k[sm, 0] - ctrl_yt_sc[sm, 0]))), 3),
                "v3_hyb_T_hot_MAE": round(float(np.mean(np.abs(c_hyb_k[sm, 2] - ctrl_yt_sc[sm, 2]))), 3),
                "v3_cnn_2d_img_MAE": round(float(np.mean(np.abs(c_cnn_im_k[sm] - ctrl_yt_im[sm]) * 100.0)), 3),
            }
        )

    torch.save(
        {
            "models": [m.state_dict() for m in mlp_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in mlp_norms],
            "tab_dim": int(data["X_tab"].shape[1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_v3_resmlp_ensemble.pt",
    )
    torch.save(
        {
            "models": [m.state_dict() for m in cnn_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in cnn_norms],
            "in_ch": int(data["X_img"].shape[1]),
            "tab_dim": int(data["X_tab"].shape[1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_v3_2dcnn_ensemble.pt",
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
            "V3_ResMLP": eval_metrics(data["y_sc"], oof_mlp, s_oof),
            "V3_2DCNN": eval_metrics(data["y_sc"], oof_cnn, s_oof, data["y_img"], oof_cnn_im),
        },
        "control_set_settled_known_dt": res_known_145,
        "control_set_all_frames_known_dt": res_known_all,
        "control_set_fully_settled_blind_160ms": res_blind_155,
        "per_control_specimen": per_ctrl,
    }
    (args.output_dir / "lenovo_v3_control_eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "lenovo_v3_control_predictions.npz",
        y_true_sc=ctrl_yt_sc,
        y_true_im=ctrl_yt_im,
        pred_mlp_k=c_mlp_k,
        pred_cnn_k=c_cnn_k,
        pred_hyb_k=c_hyb_k,
        pred_hyb_sd=c_hyb_sd,
        pred_cnn_im_k=c_cnn_im_k,
        pred_hyb_b=c_hyb_b,
        specimen_idx=ctrl_sidx,
        specimen_names=snames,
        cap_dt_next=ctrl_dt,
        z_next=data["z_next"][is_control],
        layer_next=data["layer_next"][is_control],
        bg_next=data["bg_next"][is_control],
    )

    print("\n=== V3 UNTOUCHED 7-SPECIMEN CONTROL SET — SETTLED >=145ms (cap_dt_next known) ===")
    for name, r in res_known_145.items():
        img_s = f" | 2D_img={r['img2d_all_px_MAE_C']:.2f}C (spec={r['img2d_specimen_px_MAE_C']:.2f}C)" if "img2d_all_px_MAE_C" in r else ""
        print(
            f"  {name:30s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (med={r['T_top9_roi_med_C']:.2f}C, <=0.5C:{r['T_top9_roi_pct_le_0.5C']:4.1f}%, R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (med={r['T_hot_mean_med_C']:.2f}C, <=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, <=1C:{r['T_hot_mean_pct_le_1.0C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f}){img_s}"
        )
    print("\n=== V3 UNTOUCHED CONTROL SET — ALL FRAMES (n=441, cap_dt_next known) ===")
    for name, r in res_known_all.items():
        print(
            f"  {name:30s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (med={r['T_hot_mean_med_C']:.2f}C, <=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f})"
        )
    print("\n=== V3 PER-SPECIMEN CONTROL SET BREAKDOWN ===")
    for row in per_ctrl:
        print(
            f"  {row['specimen_id']} (n={row['n_settled']:2d}): V3-MLP={row['v3_mlp_T_top9_MAE']:.2f}C | "
            f"V3-2DCNN={row['v3_cnn_T_top9_MAE']:.2f}C | V3-Hyb T_top9={row['v3_hyb_T_top9_MAE']:.2f}C | "
            f"V3-Hyb T_hot={row['v3_hyb_T_hot_MAE']:.2f}C | 2D_img={row['v3_cnn_2d_img_MAE']:.2f}C"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
