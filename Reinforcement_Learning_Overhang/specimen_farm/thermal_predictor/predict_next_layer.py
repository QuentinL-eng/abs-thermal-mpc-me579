#!/usr/bin/env python3
"""Inference & MPC helper wrapper for the Piece 1 discrete state-space thermal model.

Loads thermal_predictor_model.json and provides:
  - predict_next(T_curr, nozzle_c, fan_pct, flow, bed_c, layer_time_s, z_next_mm)
  - rollout(T_start, schedule)
  - recommend_control_move(T_curr, T_desired_next, ...)  [simple 1-step inverse MPC preview]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ControlBounds:
    nozzle_min: float = 230.0
    nozzle_max: float = 280.0
    fan_min: float = 5.0
    fan_max: float = 20.0
    flow_min: float = 0.90
    flow_max: float = 1.10
    max_dnozzle: float = 5.0
    max_dfan: float = 5.0
    max_dflow: float = 0.05


class ThermalPredictor:
    """MPC-ready discrete state-space thermal predictor (1 step = 2 layers / 0.4 mm)."""

    def __init__(self, artifact: dict) -> None:
        self.artifact = artifact
        self.a: float = float(artifact["pole_a"])
        self.theta: Dict[str, float] = {k: float(v) for k, v in artifact["theta_equilibrium"].items()}

    @classmethod
    def load(cls, path: str | Path) -> "ThermalPredictor":
        return cls(json.loads(Path(path).read_text()))

    def equilibrium_temp(
        self,
        *,
        nozzle_c: float,
        fan_pct: float,
        flow: float,
        bed_c: float,
        layer_time_s: float,
        z_mm: float,
    ) -> float:
        lt = float(np.clip(layer_time_s, 0.5, 15.0))
        zn = (float(z_mm) - 31.6) / 13.0
        fan_scaled = (float(fan_pct) - 10.0) / 5.0
        feats = {
            "intercept": 1.0,
            "noz_10c": (float(nozzle_c) - 260.0) / 10.0,
            "fan_5pct": fan_scaled,
            "fan_5pct_sq": fan_scaled ** 2,
            "flow_005": (float(flow) - 1.0) / 0.05,
            "bed_10c": (float(bed_c) - 100.0) / 10.0,
            "inv_lt": (1.0 / lt) - (1.0 / 3.0),
            "lt_s": lt - 3.0,
            "z_norm": zn,
            "z_norm_sq": zn ** 2,
        }
        return float(sum(self.theta[k] * feats[k] for k in self.theta))

    def predict_next(
        self,
        T_curr: float,
        *,
        nozzle_c: float,
        fan_pct: float,
        flow: float,
        bed_c: float,
        layer_time_s: float,
        z_next_mm: float,
    ) -> float:
        """Predict settled temperature 1 step (2 layers / 0.4 mm) ahead."""
        t_eq = self.equilibrium_temp(
            nozzle_c=nozzle_c,
            fan_pct=fan_pct,
            flow=flow,
            bed_c=bed_c,
            layer_time_s=layer_time_s,
            z_mm=z_next_mm,
        )
        return float(self.a * float(T_curr) + (1.0 - self.a) * t_eq)

    def rollout(
        self,
        T_start: float,
        steps: Sequence[Dict[str, float]],
    ) -> np.ndarray:
        """Open-loop multi-step rollout over a sequence of step dicts."""
        out = [float(T_start)]
        for st in steps:
            out.append(
                self.predict_next(
                    out[-1],
                    nozzle_c=st["nozzle_c"],
                    fan_pct=st["fan_pct"],
                    flow=st["flow"],
                    bed_c=st["bed_c"],
                    layer_time_s=st["layer_time_s"],
                    z_next_mm=st["z_mm"],
                )
            )
        return np.asarray(out, dtype=float)

    def control_jacobian_steady(self) -> Dict[str, float]:
        """Steady-state dT_eq/du sensitivities for Piece 3 MPC."""
        return dict(self.artifact["steady_state_control_gains_C"])

    def control_jacobian_one_step(self) -> Dict[str, float]:
        """One-step (2-layer) dT[k+1]/du sensitivities for Piece 3 MPC."""
        return dict(self.artifact["one_step_2layer_control_gains_C"])
