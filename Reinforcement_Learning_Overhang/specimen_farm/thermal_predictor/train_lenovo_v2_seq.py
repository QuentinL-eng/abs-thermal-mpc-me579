#!/usr/bin/env python3
"""V2 Lenovo RTX 4070 Thermal Predictor: Full-History Causal Sequence + Multiplicative Physics Settling.

Key upgrades over V1 (tested strictly on the SAME locked 10% Control Set):
  1. Full causal specimen history (0..k via Causal GRU + Multi-Head Attention) instead of a
     3-frame window -> online-identifies each specimen's thermal baseline & never loses track
     across runs of short-cap_dt frames.
  2. Exact multiplicative physics factorization for the MI48 f1=85 temporal filter:
         T_hat[k+1] = (T_bg[k] + dT_bg) + dT_settled[k+1] * gate(cap_dt[k+1], slot_xy, dT_settled, z)
     Disentangles true settled part temperature (for live MPC!) from camera settling phase.
  3. Rich radial 2D heat-spread & cooling-asymmetry features + shared 2D ConvNet frame encoder
     with 2D next-frame image decoder.
  4. Direct multi-horizon MPC lookahead heads (h = 1, 3, 5 captures = 2, 6, 10 layers ahead).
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

CROP_H, CROP_W = 36, 28
MAX_LEN = 66


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_radial_and_spatial_features(crops: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Compute rich 2D radial thermal profile + spatial asymmetry per frame (N, 15)."""
    N = len(crops)
    diff = crops - bg[:, None, None]  # (N, 36, 28)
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
        idx_max = int(np.argmax(im))
        pr, pc = divmod(idx_max, CROP_W)
        dist = np.sqrt((rr - pr) ** 2 + (cc - pc) ** 2)
        r0 = float(im[dist < 2.0].mean())
        r1 = float(im[(dist >= 2.0) & (dist < 4.5)].mean())
        r2 = float(im[(dist >= 4.5) & (dist < 8.0)].mean())
        r3 = float(im[(dist >= 8.0) & (dist < 12.0)].mean())
        # Spatial asymmetry around peak (captures fan cooling direction & motion smear)
        up = float(im[max(0, pr - 5) : pr, max(0, pc - 3) : min(CROP_W, pc + 4)].mean()) if pr > 0 else 0.0
        dn = float(im[pr + 1 : min(CROP_H, pr + 6), max(0, pc - 3) : min(CROP_W, pc + 4)].mean()) if pr < CROP_H - 1 else 0.0
        lf = float(im[max(0, pr - 3) : min(CROP_H, pr + 4), max(0, pc - 5) : pc].mean()) if pc > 0 else 0.0
        rt = float(im[max(0, pr - 3) : min(CROP_H, pr + 4), pc + 1 : min(CROP_W, pc + 6)].mean()) if pc < CROP_W - 1 else 0.0
        out[i] = [
            p99[i] / 100.0,
            p95[i] / 100.0,
            p90[i] / 100.0,
            p75[i] / 100.0,
            std_all[i] / 30.0,
            area15[i],
            area40[i],
            r0 / 100.0,
            r1 / 100.0,
            r2 / 100.0,
            r3 / 100.0,
            (up - dn) / 40.0,
            (lf - rt) / 40.0,
            (pr - 22.0) / 10.0,
            (pc - 14.0) / 10.0,
        ]
    return out


def build_specimen_sequences(npz_path: Path) -> Dict[str, np.ndarray]:
    """Pack every specimen as a padded sequence of length L=65 transitions (k=0..64 -> k+1)."""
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

    rad_feats = extract_radial_and_spatial_features(crops, bg)  # (N, 15)
    rr = np.linspace(-1.0, 1.0, CROP_H, dtype=np.float32)[:, None]
    cc = np.linspace(-1.0, 1.0, CROP_W, dtype=np.float32)[None, :]
    coord_r = np.broadcast_to(rr, (CROP_H, CROP_W))
    coord_c = np.broadcast_to(cc, (CROP_H, CROP_W))

    uniq_sids = np.unique(sidx)
    S = len(uniq_sids)
    L = MAX_LEN - 1  # 65 transitions per specimen

    # Sequence tensors
    seq_img = np.zeros((S, L, 4, CROP_H, CROP_W), dtype=np.float32)  # [crop-bg, delta_crop, coord_r, coord_c]
    seq_obs = np.zeros((S, L, 38), dtype=np.float32)                 # causal per-step features (info at <= k + next z/lt/u)
    seq_gate = np.zeros((S, L, 6), dtype=np.float32)                 # next-frame camera settling context [cap_dt_next, ...]
    seq_bg_k = np.zeros((S, L), dtype=np.float32)
    seq_y_sc = np.zeros((S, L, 3), dtype=np.float32)                 # target [T_top9, T_p95, T_hot_mean] at k+1
    seq_y_bg = np.zeros((S, L), dtype=np.float32)                    # target T_bg at k+1
    seq_y_im = np.zeros((S, L, CROP_H, CROP_W), dtype=np.float32)    # target (crop - bg)/100 at k+1
    seq_mask = np.zeros((S, L), dtype=bool)
    seq_dt_next = np.zeros((S, L), dtype=np.float32)
    seq_z_next = np.zeros((S, L), dtype=np.float32)
    seq_layer_next = np.zeros((S, L), dtype=np.int32)
    seq_names = []

    for s_pos, s_i in enumerate(uniq_sids):
        seq_names.append(str(snames[s_i]))
        idx = np.where(sidx == s_i)[0]
        idx = idx[np.argsort(layer[idx])]
        n_trans = min(len(idx) - 1, L)

        for k in range(n_trans):
            ic = idx[k]
            inxt = idx[k + 1]
            iprev = idx[max(0, k - 1)]
            if layer[inxt] - layer[ic] != 2:
                continue

            dc = (crops[ic] - bg[ic]) / 100.0
            dp = (crops[iprev] - bg[iprev]) / 100.0
            seq_img[s_pos, k, 0] = dc
            seq_img[s_pos, k, 1] = (dc - dp) * 2.0
            seq_img[s_pos, k, 2] = coord_r
            seq_img[s_pos, k, 3] = coord_c

            noz_s = (float(noz[ic]) - 260.0) / 10.0
            fan_s = (float(fan[ic]) - 10.0) / 5.0
            flow_s = (float(flow[ic]) - 1.0) / 0.05
            bed_s = (float(bed[ic]) - 100.0) / 10.0
            sx_s = (float(slot_x[ic]) - 125.0) / 60.0
            sy_s = (float(slot_y[ic]) - 90.0) / 50.0
            zn = (float(z[inxt]) - 31.6) / 13.0
            lt_c = float(np.clip(lt[ic], 0.5, 15.0))
            lt_n = float(np.clip(lt[inxt], 0.5, 15.0))
            dt_c = (float(cap_dt[ic]) - 135.0) / 30.0
            dt_n = (float(cap_dt[inxt]) - 135.0) / 30.0

            obs_vec = np.concatenate(
                [
                    np.array(
                        [
                            noz_s, fan_s, fan_s ** 2, flow_s, bed_s,
                            noz_s * fan_s, noz_s * flow_s, fan_s * flow_s,
                            sx_s, sy_s, zn, zn ** 2,
                            lt_c - 3.0, (1.0 / lt_c) - (1.0 / 3.0),
                            lt_n - 3.0, (1.0 / lt_n) - (1.0 / 3.0),
                            (float(bg[ic]) - 90.0) / 10.0,
                            (float(t_max[ic]) - float(bg[ic])) / 100.0,
                            (float(t_top9[ic]) - float(bg[ic])) / 100.0,
                            (float(t_top25[ic]) - float(bg[ic])) / 100.0,
                            (float(t_hot[ic]) - float(bg[ic])) / 100.0,
                            dt_c, dt_c ** 2,
                        ],
                        dtype=np.float32,
                    ),
                    rad_feats[ic],
                ]
            )  # 23 + 15 = 38 dims
            seq_obs[s_pos, k] = obs_vec
            seq_gate[s_pos, k] = np.array([dt_n, dt_n ** 2, dt_n ** 3, sy_s, sx_s, zn], dtype=np.float32)
            seq_bg_k[s_pos, k] = float(bg[ic])
            seq_y_sc[s_pos, k] = np.array([float(t_top9[inxt]), float(t_p95[inxt]), float(t_hot[inxt])], dtype=np.float32)
            seq_y_bg[s_pos, k] = float(bg[inxt])
            seq_y_im[s_pos, k] = (crops[inxt] - bg[inxt]) / 100.0
            seq_mask[s_pos, k] = True
            seq_dt_next[s_pos, k] = float(cap_dt[inxt])
            seq_z_next[s_pos, k] = float(z[inxt])
            seq_layer_next[s_pos, k] = int(layer[inxt])

    return {
        "seq_img": seq_img,
        "seq_obs": seq_obs,
        "seq_gate": seq_gate,
        "seq_bg_k": seq_bg_k,
        "seq_y_sc": seq_y_sc,
        "seq_y_bg": seq_y_bg,
        "seq_y_im": seq_y_im,
        "seq_mask": seq_mask,
        "seq_dt_next": seq_dt_next,
        "seq_z_next": seq_z_next,
        "seq_layer_next": seq_layer_next,
        "specimen_names": np.asarray(seq_names),
    }


class CausalSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.12) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class MultiplicativePhysicsHead(nn.Module):
    """Exact physics factorization: T[k+1] = (T_bg[k] + dT_bg) + dT_settled[k+1] * gate(cap_dt[k+1], ...)."""

    def __init__(self, hidden: int, gate_dim: int) -> None:
        super().__init__()
        # Branch 1: Predicts true settled excess temps [dT_top9, dT_p95, dT_hot] > 0 (ZERO cap_dt_next input!)
        self.settled_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        # Small background residual dT_bg[k+1] conditioned on hidden + gate_in (since cap_dt slightly shifts bg)
        self.bg_head = nn.Sequential(
            nn.Linear(hidden + gate_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Branch 2: Multiplicative camera settling gate in (0.15, 1.35), anchored smoothly near 1.0 at settled dt
        self.gate_net = nn.Sequential(
            nn.Linear(gate_dim + 3, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 3),
        )
        # Direct multi-horizon MPC settled-temp lookahead heads: h=3 (6 layers) & h=5 (10 layers)
        self.h3_head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.h5_head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(
        self,
        h: torch.Tensor,
        gate_in: torch.Tensor,
        bg_k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # True settled excess temperature above bed (in deg C)
        dt_settled = F.softplus(self.settled_head(h) + 1.5) * 40.0  # smooth positive, ~60-120 C init
        d_bg = self.bg_head(torch.cat([h, gate_in], dim=-1)).squeeze(-1) * 2.0
        bg_next_hat = bg_k + d_bg

        # Multiplicative gate: 0.15 + 1.25 * sigmoid(...)
        g_inp = torch.cat([gate_in, dt_settled / 100.0], dim=-1)
        gate = 0.15 + 1.25 * torch.sigmoid(self.gate_net(g_inp))
        t_next_hat = bg_next_hat.unsqueeze(-1) + dt_settled * gate

        t_settled_hat = bg_k.unsqueeze(-1) + dt_settled
        t_h3_hat = bg_k.unsqueeze(-1) + F.softplus(self.h3_head(h) + 1.5) * 40.0
        t_h5_hat = bg_k.unsqueeze(-1) + F.softplus(self.h5_head(h) + 1.5) * 40.0
        return t_next_hat, t_settled_hat, bg_next_hat, t_h3_hat, t_h5_hat


class PhysicsFactorizedSeqNet(nn.Module):
    """V2-A: Full-History Causal GRU + Causal Self-Attention + Multiplicative Physics Settling."""

    def __init__(self, obs_dim: int, gate_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.12)
        self.attn = CausalSelfAttentionBlock(hidden, heads=4, dropout=0.12)
        self.head = MultiplicativePhysicsHead(hidden, gate_dim)

    def forward(self, obs: torch.Tensor, gate_in: torch.Tensor, bg_k: torch.Tensor):
        x = self.in_proj(obs)
        h, _ = self.gru(x)
        h = self.attn(h + x)
        return self.head(h, gate_in, bg_k)


class SharedFrameCNN(nn.Module):
    """Lightweight shared 2D ConvNet encoding each 36x28 thermal image into a 48-d spatial vector."""

    def __init__(self, in_ch: int = 4, emb_dim: int = 48) -> None:
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.c2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU())
        self.c3 = nn.Sequential(nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU())
        self.proj = nn.Sequential(nn.Linear(48 * 2, emb_dim), nn.LayerNorm(emb_dim), nn.SiLU())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.c1(x)
        f2 = self.c2(f1)
        f3 = self.c3(f2)
        emb = self.proj(torch.cat([f3.mean(dim=(2, 3)), f3.amax(dim=(2, 3))], dim=-1))
        return emb, f1, f2, f3


class SpatioTemporal2DCNN_GRU(nn.Module):
    """V2-B: Shared 2D Thermal Image Encoder + Full-History Causal GRU + Physics Head + 2D Decoder."""

    def __init__(self, obs_dim: int, gate_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.frame_cnn = SharedFrameCNN(in_ch=4, emb_dim=48)
        self.fuse = nn.Sequential(
            nn.Linear(obs_dim + 48, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.12)
        self.attn = CausalSelfAttentionBlock(hidden, heads=4, dropout=0.12)
        self.head = MultiplicativePhysicsHead(hidden, gate_dim)

        # Compact 2D image decoder conditioned on causal state + gate_in
        self.dec_cond = nn.Linear(hidden + gate_dim, 48 * 2)
        self.dec1 = nn.Sequential(nn.Conv2d(48 + 32, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.dec2 = nn.Sequential(nn.Conv2d(24 + 16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.out_img = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, imgs: torch.Tensor, obs: torch.Tensor, gate_in: torch.Tensor, bg_k: torch.Tensor):
        B, L, C, H, W = imgs.shape
        flat_imgs = imgs.reshape(B * L, C, H, W)
        emb, f1, f2, f3 = self.frame_cnn(flat_imgs)
        emb_seq = emb.reshape(B, L, -1)

        x = self.fuse(torch.cat([obs, emb_seq], dim=-1))
        h, _ = self.gru(x)
        h = self.attn(h + x)
        t_next_hat, t_settled_hat, bg_next_hat, t_h3_hat, t_h5_hat = self.head(h, gate_in, bg_k)

        # FiLM-modulated 2D next-frame image prediction
        cond = torch.cat([h, gate_in], dim=-1).reshape(B * L, -1)
        gamma, beta = self.dec_cond(cond).chunk(2, dim=-1)
        f3_mod = f3 * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        u1 = F.interpolate(f3_mod, size=f2.shape[2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, f2], dim=1))
        u2 = F.interpolate(u1, size=f1.shape[2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, f1], dim=1))
        pred_img = self.out_img(u2).reshape(B, L, H, W)
        return t_next_hat, t_settled_hat, bg_next_hat, t_h3_hat, t_h5_hat, pred_img


def compute_sequence_loss(
    t_next_hat: torch.Tensor,
    t_settled_hat: torch.Tensor,
    bg_next_hat: torch.Tensor,
    t_h3_hat: torch.Tensor,
    t_h5_hat: torch.Tensor,
    y_sc: torch.Tensor,
    y_bg: torch.Tensor,
    mask: torch.Tensor,
    dt_next: torch.Tensor,
    pred_img: torch.Tensor | None = None,
    y_im: torch.Tensor | None = None,
) -> torch.Tensor:
    # 1. Primary next-step temperature loss (weight T_hot_mean and T_top9 evenly in normalized deg C scale)
    scale = torch.tensor([2.5, 2.5, 1.0], device=y_sc.device)
    err_1 = (t_next_hat - y_sc) / scale
    # Emphasize settled frames slightly (1.5x) while learning settling physics from ALL frames
    w_step = torch.where(dt_next >= 145.0, 1.5, 1.0) * mask.float()
    loss_1 = (F.smooth_l1_loss(err_1, torch.zeros_like(err_1), beta=0.25, reduction="none").mean(dim=-1) * w_step).sum() / w_step.sum().clamp_min(1.0)

    # 2. Direct anchor on Branch 1 (t_settled_hat) using genuinely settled frames (>= 158 ms) so Branch 1 stays calibrated!
    m_pure = mask & (dt_next >= 158.0)
    if m_pure.any():
        err_s = (t_settled_hat[m_pure] - y_sc[m_pure]) / scale
        loss_s = F.smooth_l1_loss(err_s, torch.zeros_like(err_s), beta=0.25)
    else:
        loss_s = torch.tensor(0.0, device=y_sc.device)

    # 3. Background next-step prediction loss
    loss_bg = (F.smooth_l1_loss(bg_next_hat, y_bg, beta=0.3, reduction="none") * mask.float()).sum() / mask.float().sum().clamp_min(1.0)

    # 4. Multi-horizon MPC lookahead loss (h=3 and h=5 settled targets)
    loss_mh = torch.tensor(0.0, device=y_sc.device)
    for h_step, pred_h in [(2, t_h3_hat), (4, t_h5_hat)]:  # shift +2 => 3 captures ahead; +4 => 5 captures ahead
        m_h = mask[:, :-h_step] & mask[:, h_step:] & (dt_next[:, h_step:] >= 150.0)
        if m_h.any():
            eh = (pred_h[:, :-h_step][m_h] - y_sc[:, h_step:][m_h]) / scale
            loss_mh = loss_mh + 0.25 * F.smooth_l1_loss(eh, torch.zeros_like(eh), beta=0.35)

    loss = loss_1 + 0.4 * loss_s + 0.25 * loss_bg + loss_mh

    if pred_img is not None and y_im is not None:
        px_w = (1.0 + 3.0 * (y_im > 0.15).float()) * mask[:, :, None, None].float()
        loss_im = (px_w * F.smooth_l1_loss(pred_img, y_im, beta=0.05, reduction="none")).sum() / px_w.sum().clamp_min(1.0)
        loss = loss + 1.5 * loss_im

    return loss


def fit_norm(arr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals = arr[mask]
    mu = vals.mean(axis=0, keepdims=True)
    sd = np.maximum(vals.std(axis=0, keepdims=True), 1e-4)
    return mu.astype(np.float32), sd.astype(np.float32)


def make_blind_gate(gate_arr: np.ndarray, fixed_dt_ms: float = 160.0) -> np.ndarray:
    out = gate_arr.copy()
    dt_s = (fixed_dt_ms - 135.0) / 30.0
    out[..., 0] = dt_s
    out[..., 1] = dt_s ** 2
    out[..., 2] = dt_s ** 3
    return out


def eval_metrics_flat(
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
    parser.add_argument("--seq-epochs", type=int, default=320)
    parser.add_argument("--cnn-epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seqs = build_specimen_sequences(args.dataset)
    split = json.loads(args.split.read_text())
    control_names = set(split["control_specimens"])
    snames = seqs["specimen_names"]

    ctrl_idx = np.array([i for i, s in enumerate(snames) if str(s) in control_names], dtype=np.int32)
    tr_idx = np.array([i for i, s in enumerate(snames) if str(s) not in control_names], dtype=np.int32)
    print(f"V2 Training pool: {len(tr_idx)} specimens | Locked Control Set (UNTOUCHED): {len(ctrl_idx)} specimens")

    fold_groups = [tr_idx[f :: args.cv_folds] for f in range(args.cv_folds)]

    # --- 1. Train V2-A: PhysicsFactorizedSeqNet (5-fold ensemble) ---
    t0 = time.time()
    oof_seq = np.zeros_like(seqs["seq_y_sc"])
    seq_models, seq_norms = [], []
    for fi, va_s in enumerate(fold_groups):
        tr_s = np.array([i for i in tr_idx if i not in set(va_s)], dtype=np.int32)
        set_seed(args.seed + fi)
        obs_mu, obs_sd = fit_norm(seqs["seq_obs"][tr_s], seqs["seq_mask"][tr_s])
        g_mu, g_sd = fit_norm(seqs["seq_gate"][tr_s], seqs["seq_mask"][tr_s])

        obs_tr = torch.from_numpy(((seqs["seq_obs"][tr_s] - obs_mu) / obs_sd).astype(np.float32)).to(device)
        gate_tr = torch.from_numpy(((seqs["seq_gate"][tr_s] - g_mu) / g_sd).astype(np.float32)).to(device)
        bg_tr = torch.from_numpy(seqs["seq_bg_k"][tr_s]).to(device)
        ysc_tr = torch.from_numpy(seqs["seq_y_sc"][tr_s]).to(device)
        ybg_tr = torch.from_numpy(seqs["seq_y_bg"][tr_s]).to(device)
        msk_tr = torch.from_numpy(seqs["seq_mask"][tr_s]).to(device)
        dt_tr = torch.from_numpy(seqs["seq_dt_next"][tr_s]).to(device)

        obs_va = torch.from_numpy(((seqs["seq_obs"][va_s] - obs_mu) / obs_sd).astype(np.float32)).to(device)
        gate_va = torch.from_numpy(((seqs["seq_gate"][va_s] - g_mu) / g_sd).astype(np.float32)).to(device)
        bg_va = torch.from_numpy(seqs["seq_bg_k"][va_s]).to(device)
        ysc_va = torch.from_numpy(seqs["seq_y_sc"][va_s]).to(device)
        msk_va = torch.from_numpy(seqs["seq_mask"][va_s]).to(device)
        dt_va = torch.from_numpy(seqs["seq_dt_next"][va_s]).to(device)

        model = PhysicsFactorizedSeqNet(obs_dim=seqs["seq_obs"].shape[-1], gate_dim=seqs["seq_gate"].shape[-1], hidden=128).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=4e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.seq_epochs, eta_min=1e-4)

        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        n_s = len(tr_s)
        for _ in range(args.seq_epochs):
            model.train()
            perm = torch.randperm(n_s, device=device)
            for st in range(0, n_s, 16):
                bi = perm[st : st + 16]
                tn, ts, bn, th3, th5 = model(obs_tr[bi], gate_tr[bi], bg_tr[bi])
                loss = compute_sequence_loss(tn, ts, bn, th3, th5, ysc_tr[bi], ybg_tr[bi], msk_tr[bi], dt_tr[bi])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vn, _, _, _, _ = model(obs_va, gate_va, bg_va)
                vm = msk_va & (dt_va >= 145.0)
                ve = (vn[vm] - ysc_va[vm]).abs()
                vscore = float((ve[:, 0].mean() / 2.5 + ve[:, 2].mean()).item())
                if vscore < best_val:
                    best_val = vscore
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vn, _, _, _, _ = model(obs_va, gate_va, bg_va)
            oof_seq[va_s] = vn.cpu().numpy()
        seq_models.append(model)
        seq_norms.append({"obs_mu": obs_mu, "obs_sd": obs_sd, "g_mu": g_mu, "g_sd": g_sd})
        vm_np = seqs["seq_mask"][va_s] & (seqs["seq_dt_next"][va_s] >= 145.0)
        e9 = np.mean(np.abs(oof_seq[va_s][vm_np, 0] - seqs["seq_y_sc"][va_s][vm_np, 0]))
        eh = np.mean(np.abs(oof_seq[va_s][vm_np, 2] - seqs["seq_y_sc"][va_s][vm_np, 2]))
        print(f"  [V2-SeqGRU] Fold {fi+1}/{args.cv_folds}: val settled T_top9={e9:.2f}C | T_hot_mean={eh:.2f}C")
    t_seq = time.time() - t0
    print(f"Finished V2-A PhysicsFactorizedSeqNet 5-fold ensemble in {t_seq:.1f}s")

    # --- 2. Train V2-B: SpatioTemporal2DCNN_GRU (5-fold ensemble) ---
    t1 = time.time()
    oof_cnn = np.zeros_like(seqs["seq_y_sc"])
    oof_cnn_im = np.zeros_like(seqs["seq_y_im"])
    cnn_models, cnn_norms = [], []
    for fi, va_s in enumerate(fold_groups):
        tr_s = np.array([i for i in tr_idx if i not in set(va_s)], dtype=np.int32)
        set_seed(args.seed + 200 + fi)
        obs_mu, obs_sd = fit_norm(seqs["seq_obs"][tr_s], seqs["seq_mask"][tr_s])
        g_mu, g_sd = fit_norm(seqs["seq_gate"][tr_s], seqs["seq_mask"][tr_s])

        img_tr = torch.from_numpy(seqs["seq_img"][tr_s]).to(device)
        obs_tr = torch.from_numpy(((seqs["seq_obs"][tr_s] - obs_mu) / obs_sd).astype(np.float32)).to(device)
        gate_tr = torch.from_numpy(((seqs["seq_gate"][tr_s] - g_mu) / g_sd).astype(np.float32)).to(device)
        bg_tr = torch.from_numpy(seqs["seq_bg_k"][tr_s]).to(device)
        ysc_tr = torch.from_numpy(seqs["seq_y_sc"][tr_s]).to(device)
        ybg_tr = torch.from_numpy(seqs["seq_y_bg"][tr_s]).to(device)
        yim_tr = torch.from_numpy(seqs["seq_y_im"][tr_s]).to(device)
        msk_tr = torch.from_numpy(seqs["seq_mask"][tr_s]).to(device)
        dt_tr = torch.from_numpy(seqs["seq_dt_next"][tr_s]).to(device)

        img_va = torch.from_numpy(seqs["seq_img"][va_s]).to(device)
        obs_va = torch.from_numpy(((seqs["seq_obs"][va_s] - obs_mu) / obs_sd).astype(np.float32)).to(device)
        gate_va = torch.from_numpy(((seqs["seq_gate"][va_s] - g_mu) / g_sd).astype(np.float32)).to(device)
        bg_va = torch.from_numpy(seqs["seq_bg_k"][va_s]).to(device)
        ysc_va = torch.from_numpy(seqs["seq_y_sc"][va_s]).to(device)
        msk_va = torch.from_numpy(seqs["seq_mask"][va_s]).to(device)
        dt_va = torch.from_numpy(seqs["seq_dt_next"][va_s]).to(device)

        model = SpatioTemporal2DCNN_GRU(obs_dim=seqs["seq_obs"].shape[-1], gate_dim=seqs["seq_gate"].shape[-1], hidden=128).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.cnn_epochs, eta_min=1e-4)

        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        n_s = len(tr_s)
        for _ in range(args.cnn_epochs):
            model.train()
            perm = torch.randperm(n_s, device=device)
            for st in range(0, n_s, 12):
                bi = perm[st : st + 12]
                bx_im = img_tr[bi]
                by_im = yim_tr[bi]
                if np.random.random() < 0.5:
                    bx_im = torch.flip(bx_im, dims=[-1]).clone()
                    bx_im[:, :, 3] = -bx_im[:, :, 3]
                    by_im = torch.flip(by_im, dims=[-1])
                tn, ts, bn, th3, th5, pim = model(bx_im, obs_tr[bi], gate_tr[bi], bg_tr[bi])
                loss = compute_sequence_loss(tn, ts, bn, th3, th5, ysc_tr[bi], ybg_tr[bi], msk_tr[bi], dt_tr[bi], pim, by_im)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vn, _, _, _, _, _ = model(img_va, obs_va, gate_va, bg_va)
                vm = msk_va & (dt_va >= 145.0)
                ve = (vn[vm] - ysc_va[vm]).abs()
                vscore = float((ve[:, 0].mean() / 2.5 + ve[:, 2].mean()).item())
                if vscore < best_val:
                    best_val = vscore
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vn, _, _, _, _, vim = model(img_va, obs_va, gate_va, bg_va)
            oof_cnn[va_s] = vn.cpu().numpy()
            oof_cnn_im[va_s] = vim.cpu().numpy()
        cnn_models.append(model)
        cnn_norms.append({"obs_mu": obs_mu, "obs_sd": obs_sd, "g_mu": g_mu, "g_sd": g_sd})
        vm_np = seqs["seq_mask"][va_s] & (seqs["seq_dt_next"][va_s] >= 145.0)
        e9 = np.mean(np.abs(oof_cnn[va_s][vm_np, 0] - seqs["seq_y_sc"][va_s][vm_np, 0]))
        eh = np.mean(np.abs(oof_cnn[va_s][vm_np, 2] - seqs["seq_y_sc"][va_s][vm_np, 2]))
        eim = np.mean(np.abs(oof_cnn_im[va_s][vm_np] - seqs["seq_y_im"][va_s][vm_np]) * 100.0)
        print(f"  [V2-2DCNN-GRU] Fold {fi+1}/{args.cv_folds}: val settled T_top9={e9:.2f}C | T_hot_mean={eh:.2f}C | 2D_img={eim:.2f}C")
    t_cnn = time.time() - t1
    print(f"Finished V2-B SpatioTemporal2DCNN_GRU 5-fold ensemble in {t_cnn:.1f}s")

    # Learn optimal blend weight STRICTLY on internal 59-specimen OOF
    tr_m_oof = seqs["seq_mask"][tr_idx] & (seqs["seq_dt_next"][tr_idx] >= 145.0)
    best_w = np.zeros(3, dtype=np.float32)
    for j in range(3):
        grid = np.linspace(0.0, 1.0, 41)
        errs = [
            float(np.mean(np.abs((w * oof_cnn[tr_idx][tr_m_oof, j] + (1 - w) * oof_seq[tr_idx][tr_m_oof, j]) - seqs["seq_y_sc"][tr_idx][tr_m_oof, j])))
            for w in grid
        ]
        best_w[j] = float(grid[int(np.argmin(errs))])
    print(f"Internal-OOF optimal V2 blend weight for 2DCNN-GRU [T_top9, T_p95, T_hot_mean]: {best_w.round(2).tolist()}")

    # --- 3. Evaluate ONCE on the untouched 7-specimen Control Set ---
    c_img = seqs["seq_img"][ctrl_idx]
    c_obs = seqs["seq_obs"][ctrl_idx]
    c_gate_k = seqs["seq_gate"][ctrl_idx]
    c_gate_b = make_blind_gate(c_gate_k, 160.0)
    c_bg_k = seqs["seq_bg_k"][ctrl_idx]
    c_y_sc = seqs["seq_y_sc"][ctrl_idx]
    c_y_im = seqs["seq_y_im"][ctrl_idx]
    c_msk = seqs["seq_mask"][ctrl_idx]
    c_dt = seqs["seq_dt_next"][ctrl_idx]

    def pred_seq_ens(gate_np: np.ndarray):
        ps, pset, ph3, ph5 = [], [], [], []
        bg_g = torch.from_numpy(c_bg_k).to(device)
        for m, n in zip(seq_models, seq_norms):
            ob_g = torch.from_numpy(((c_obs - n["obs_mu"]) / n["obs_sd"]).astype(np.float32)).to(device)
            ga_g = torch.from_numpy(((gate_np - n["g_mu"]) / n["g_sd"]).astype(np.float32)).to(device)
            with torch.no_grad():
                tn, ts, _, th3, th5 = m(ob_g, ga_g, bg_g)
                ps.append(tn.cpu().numpy())
                pset.append(ts.cpu().numpy())
                ph3.append(th3.cpu().numpy())
                ph5.append(th5.cpu().numpy())
        arr = np.stack(ps, axis=0)
        return arr.mean(0), arr.std(0), np.mean(pset, 0), np.mean(ph3, 0), np.mean(ph5, 0)

    def pred_cnn_ens(gate_np: np.ndarray):
        ps, pset, pims, ph3, ph5 = [], [], [], [], []
        im_g = torch.from_numpy(c_img).to(device)
        bg_g = torch.from_numpy(c_bg_k).to(device)
        for m, n in zip(cnn_models, cnn_norms):
            ob_g = torch.from_numpy(((c_obs - n["obs_mu"]) / n["obs_sd"]).astype(np.float32)).to(device)
            ga_g = torch.from_numpy(((gate_np - n["g_mu"]) / n["g_sd"]).astype(np.float32)).to(device)
            with torch.no_grad():
                tn, ts, _, th3, th5, pim = m(im_g, ob_g, ga_g, bg_g)
                ps.append(tn.cpu().numpy())
                pset.append(ts.cpu().numpy())
                pims.append(pim.cpu().numpy())
                ph3.append(th3.cpu().numpy())
                ph5.append(th5.cpu().numpy())
        arr = np.stack(ps, axis=0)
        return arr.mean(0), arr.std(0), np.mean(pset, 0), np.mean(pims, 0), np.mean(ph3, 0), np.mean(ph5, 0)

    c_seq_k, c_seq_sd, c_seq_set, c_seq_h3, c_seq_h5 = pred_seq_ens(c_gate_k)
    c_seq_b, _, _, _, _ = pred_seq_ens(c_gate_b)
    c_cnn_k, c_cnn_sd, c_cnn_set, c_cnn_im_k, c_cnn_h3, c_cnn_h5 = pred_cnn_ens(c_gate_k)
    c_cnn_b, _, _, c_cnn_im_b, _, _ = pred_cnn_ens(c_gate_b)

    w = best_w[None, None, :]
    c_hyb_k = w * c_cnn_k + (1 - w) * c_seq_k
    c_hyb_b = w * c_cnn_b + (1 - w) * c_seq_b
    c_hyb_set = w * c_cnn_set + (1 - w) * c_seq_set
    c_hyb_h3 = w * c_cnn_h3 + (1 - w) * c_seq_h3
    c_hyb_h5 = w * c_cnn_h5 + (1 - w) * c_seq_h5
    c_hyb_sd = np.sqrt((w * c_cnn_sd) ** 2 + ((1 - w) * c_seq_sd) ** 2)

    # Match V1 evaluation subset (k >= 2 so exact same 441 / 164 / 114 control frames as V1!)
    valid_k2 = c_msk.copy()
    valid_k2[:, :2] = False
    m_all = valid_k2
    m_set145 = valid_k2 & (c_dt >= 145.0)
    m_set155 = valid_k2 & (c_dt >= 155.0)

    res_known_145 = {
        "V2-A PhysicsFactorizedSeqNet": eval_metrics_flat(c_y_sc, c_seq_k, m_set145, yp_sd=c_seq_sd),
        "V2-B SpatioTemporal2DCNN_GRU": eval_metrics_flat(c_y_sc, c_cnn_k, m_set145, c_y_im, c_cnn_im_k, c_cnn_sd),
        "V2-C Hybrid Physics Ensemble": eval_metrics_flat(c_y_sc, c_hyb_k, m_set145, c_y_im, c_cnn_im_k, c_hyb_sd),
    }
    res_known_all = {
        "V2-A PhysicsFactorizedSeqNet": eval_metrics_flat(c_y_sc, c_seq_k, m_all),
        "V2-B SpatioTemporal2DCNN_GRU": eval_metrics_flat(c_y_sc, c_cnn_k, m_all, c_y_im, c_cnn_im_k),
        "V2-C Hybrid Physics Ensemble": eval_metrics_flat(c_y_sc, c_hyb_k, m_all, c_y_im, c_cnn_im_k),
    }
    res_blind_155 = {
        "V2-A Settled Branch (zero cap_dt)": eval_metrics_flat(c_y_sc, c_seq_set, m_set155),
        "V2-B Settled Branch (zero cap_dt)": eval_metrics_flat(c_y_sc, c_cnn_set, m_set155),
        "V2-C Hybrid Settled Branch": eval_metrics_flat(c_y_sc, c_hyb_set, m_set155),
        "V2-C Hybrid (blind 160ms gate)": eval_metrics_flat(c_y_sc, c_hyb_b, m_set155, c_y_im, c_cnn_im_b),
    }
    # Multi-horizon MPC lookahead accuracy on untouched Control Set (settled >= 150 ms targets)
    m_h3 = c_msk[:, :-2] & c_msk[:, 2:] & (c_dt[:, 2:] >= 150.0)
    m_h5 = c_msk[:, :-4] & c_msk[:, 4:] & (c_dt[:, 4:] >= 150.0)
    res_multi_horizon = {
        "h3_6layers_1.2mm_ahead": eval_metrics_flat(c_y_sc[:, 2:], c_hyb_h3[:, :-2], m_h3),
        "h5_10layers_2.0mm_ahead": eval_metrics_flat(c_y_sc[:, 4:], c_hyb_h5[:, :-4], m_h5),
    }

    per_ctrl = []
    for loc_i, si in enumerate(ctrl_idx):
        sm = m_set145[loc_i]
        per_ctrl.append(
            {
                "specimen_id": str(snames[si]),
                "n_settled": int(sm.sum()),
                "v2_seq_T_top9_MAE": round(float(np.mean(np.abs(c_seq_k[loc_i, sm, 0] - c_y_sc[loc_i, sm, 0]))), 3),
                "v2_cnn_T_top9_MAE": round(float(np.mean(np.abs(c_cnn_k[loc_i, sm, 0] - c_y_sc[loc_i, sm, 0]))), 3),
                "v2_hyb_T_top9_MAE": round(float(np.mean(np.abs(c_hyb_k[loc_i, sm, 0] - c_y_sc[loc_i, sm, 0]))), 3),
                "v2_hyb_T_hot_MAE": round(float(np.mean(np.abs(c_hyb_k[loc_i, sm, 2] - c_y_sc[loc_i, sm, 2]))), 3),
                "v2_cnn_2d_img_MAE": round(float(np.mean(np.abs(c_cnn_im_k[loc_i, sm] - c_y_im[loc_i, sm]) * 100.0)), 3),
            }
        )

    # Save V2 checkpoints & reports
    torch.save(
        {
            "models": [m.state_dict() for m in seq_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in seq_norms],
            "obs_dim": int(seqs["seq_obs"].shape[-1]),
            "gate_dim": int(seqs["seq_gate"].shape[-1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_v2_seqgru_ensemble.pt",
    )
    torch.save(
        {
            "models": [m.state_dict() for m in cnn_models],
            "norms": [{k: v.tolist() for k, v in n.items()} for n in cnn_norms],
            "obs_dim": int(seqs["seq_obs"].shape[-1]),
            "gate_dim": int(seqs["seq_gate"].shape[-1]),
            "blend_w_cnn": best_w.tolist(),
        },
        args.output_dir / "lenovo_v2_2dcnn_gru_ensemble.pt",
    )

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_time_seq_s": round(t_seq, 2),
        "train_time_cnn_s": round(t_cnn, 2),
        "n_train_specimens": int(len(tr_idx)),
        "n_control_specimens": int(len(ctrl_idx)),
        "control_specimens": [str(snames[i]) for i in ctrl_idx],
        "oof_blend_w_cnn": best_w.round(4).tolist(),
        "internal_5fold_oof_settled": {
            "V2-A_SeqGRU": eval_metrics_flat(seqs["seq_y_sc"][tr_idx], oof_seq[tr_idx], tr_m_oof),
            "V2-B_2DCNN_GRU": eval_metrics_flat(seqs["seq_y_sc"][tr_idx], oof_cnn[tr_idx], tr_m_oof, seqs["seq_y_im"][tr_idx], oof_cnn_im[tr_idx]),
        },
        "control_set_settled_known_dt": res_known_145,
        "control_set_all_frames_known_dt": res_known_all,
        "control_set_fully_settled_blind": res_blind_155,
        "control_set_multi_horizon_mpc": res_multi_horizon,
        "per_control_specimen": per_ctrl,
    }
    (args.output_dir / "lenovo_v2_control_eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "lenovo_v2_control_predictions.npz",
        y_true_sc=c_y_sc,
        y_true_im=c_y_im,
        pred_seq_k=c_seq_k,
        pred_cnn_k=c_cnn_k,
        pred_hyb_k=c_hyb_k,
        pred_hyb_sd=c_hyb_sd,
        pred_hyb_settled=c_hyb_set,
        pred_hyb_h3=c_hyb_h3,
        pred_hyb_h5=c_hyb_h5,
        pred_cnn_im_k=c_cnn_im_k,
        mask=c_msk,
        cap_dt_next=c_dt,
        z_next=seqs["seq_z_next"][ctrl_idx],
        layer_next=seqs["seq_layer_next"][ctrl_idx],
        bg_next=seqs["seq_y_bg"][ctrl_idx],
        control_names=np.asarray([str(snames[i]) for i in ctrl_idx]),
    )

    print("\n=== V2 UNTOUCHED 7-SPECIMEN CONTROL SET — SETTLED >=145ms (cap_dt_next known) ===")
    for name, r in res_known_145.items():
        img_s = f" | 2D_img={r['img2d_all_px_MAE_C']:.2f}C (spec={r['img2d_specimen_px_MAE_C']:.2f}C)" if "img2d_all_px_MAE_C" in r else ""
        print(
            f"  {name:30s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (med={r['T_top9_roi_med_C']:.2f}C, <=0.5C:{r['T_top9_roi_pct_le_0.5C']:4.1f}%, R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (med={r['T_hot_mean_med_C']:.2f}C, <=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, <=1C:{r['T_hot_mean_pct_le_1.0C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f}){img_s}"
        )

    print("\n=== V2 UNTOUCHED CONTROL SET — ALL FRAMES (n=441, cap_dt_next known) ===")
    for name, r in res_known_all.items():
        print(
            f"  {name:30s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (R2={r['T_top9_roi_R2']:.4f}) | "
            f"T_hot={r['T_hot_mean_MAE_C']:.2f}C (med={r['T_hot_mean_med_C']:.2f}C, <=0.5C:{r['T_hot_mean_pct_le_0.5C']:4.1f}%, R2={r['T_hot_mean_R2']:.4f})"
        )

    print("\n=== V2 MULTI-HORIZON MPC LOOKAHEAD (ZERO cap_dt_next, settled >=150ms targets) ===")
    for hname, r in res_multi_horizon.items():
        print(f"  {hname:26s}: T_top9={r['T_top9_roi_MAE_C']:.2f}C (R2={r['T_top9_roi_R2']:.4f}) | T_hot={r['T_hot_mean_MAE_C']:.2f}C (R2={r['T_hot_mean_R2']:.4f})")

    print("\n=== V2 PER-SPECIMEN CONTROL SET BREAKDOWN ===")
    for row in per_ctrl:
        print(
            f"  {row['specimen_id']} (n={row['n_settled']:2d}): SeqGRU={row['v2_seq_T_top9_MAE']:.2f}C | "
            f"2DCNN-GRU={row['v2_cnn_T_top9_MAE']:.2f}C | Hybrid T_top9={row['v2_hyb_T_top9_MAE']:.2f}C | "
            f"Hybrid T_hot={row['v2_hyb_T_hot_MAE']:.2f}C | 2D_img={row['v2_cnn_2d_img_MAE']:.2f}C"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
