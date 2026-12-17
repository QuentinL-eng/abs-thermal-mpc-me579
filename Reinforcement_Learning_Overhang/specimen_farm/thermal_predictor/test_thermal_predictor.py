#!/usr/bin/env python3
"""Unit tests for the Piece 1 thermal extraction & state-space predictor pipeline."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from extract_thermal_dataset import parse_condition, settling_curve
from predict_next_layer import ThermalPredictor
from train_thermal_predictor import build_eq_matrix, fit_state_space_arx, rollout_state_space


class TestThermalPredictor(unittest.TestCase):
    def test_parse_condition(self) -> None:
        self.assertEqual(
            parse_condition("baseline ABS 260C fan 10% flow 1.00"),
            ("baseline", 260.0, 10.0, 1.0),
        )
        self.assertEqual(
            parse_condition("flow095: nozzle 260C fan 10% flow 0.95"),
            ("flow095", 260.0, 10.0, 0.95),
        )
        self.assertEqual(
            parse_condition("fan20: nozzle 260C fan 20% flow 1.0"),
            ("fan20", 260.0, 20.0, 1.0),
        )

    def test_settling_curve_monotonic_and_bounded(self) -> None:
        dts = np.array([80.0, 100.0, 120.0, 140.0, 160.0, 180.0])
        s = settling_curve(dts, 0.0, 113.0, 3.5)
        self.assertTrue(np.all(np.diff(s) >= 0.0))
        self.assertTrue(np.all((s >= 0.0) & (s <= 1.0)))

    def test_state_space_recovers_synthetic_dynamics(self) -> None:
        rng = np.random.default_rng(7)
        true_a = 0.72
        # Build synthetic 6-specimen dataset with varying nozzle, fan, flow, bed
        specs = [
            ("S1", 260.0, 10.0, 1.00, 100.0),
            ("S2", 240.0, 10.0, 1.00, 100.0),
            ("S3", 280.0, 10.0, 1.00, 100.0),
            ("S4", 260.0, 5.0, 1.00, 100.0),
            ("S5", 260.0, 20.0, 1.00, 100.0),
            ("S6", 260.0, 10.0, 1.10, 100.0),
            ("S7", 260.0, 10.0, 1.00, 110.0),
        ]
        # True theta matching BASE_EQ_FEATURES (incl. fan_5pct_sq)
        true_theta = np.array([170.0, 7.5, -5.0, -2.5, 5.0, 4.0, 40.0, -5.0, 0.0, -10.0])
        seqs = {}
        z = np.linspace(18.6, 44.6, 66)
        lt = 2.4 + 1.6 * ((z - 31.6) / 13.0) ** 2
        for sid, noz, fan, flow, bed in specs:
            g = pd.DataFrame(
                {
                    "specimen_id": sid,
                    "layer": np.arange(93, 93 + 2 * 66, 2),
                    "z_mm": z,
                    "layer_time_s": lt,
                    "nozzle_c": noz,
                    "fan_pct": fan,
                    "flow": flow,
                    "bed_setpoint_c": bed,
                    "is_settled": rng.random(66) > 0.45,
                }
            )
            g.loc[0, "is_settled"] = True
            g.loc[65, "is_settled"] = True
            X = build_eq_matrix(g, with_interactions=False)
            T_eq = X @ true_theta
            T = np.empty(66)
            T[0] = T_eq[0] - 12.0
            for k in range(1, 66):
                T[k] = true_a * T[k - 1] + (1.0 - true_a) * T_eq[k]
            g["T_top9_roi"] = T + rng.normal(0.0, 0.15, size=66)
            seqs[sid] = g

        fit = fit_state_space_arx(seqs, list(seqs.keys()), with_interactions=False, l2_reg=1e-4)
        self.assertAlmostEqual(fit["a"], true_a, delta=0.05)
        self.assertAlmostEqual(fit["theta"][1], 7.5, delta=0.5)   # nozzle gain
        self.assertAlmostEqual(fit["theta"][2], -5.0, delta=0.5)  # fan linear
        self.assertAlmostEqual(fit["theta"][3], -2.5, delta=0.5)  # fan quadratic
        self.assertAlmostEqual(fit["theta"][4], 5.0, delta=0.5)   # flow gain

        roll = rollout_state_space(fit, seqs["S1"], 0, 65, float(seqs["S1"]["T_top9_roi"].iloc[0]))
        mae = float(np.mean(np.abs(roll - seqs["S1"]["T_top9_roi"].to_numpy())))
        self.assertLess(mae, 0.8)

    def test_predictor_wrapper_loads_and_steps(self) -> None:
        model_path = Path("outputs/piece1_thermal_predictor/thermal_predictor_model.json")
        if not model_path.exists():
            self.skipTest("Model artifact not generated yet")
        pred = ThermalPredictor.load(model_path)
        t_base = pred.predict_next(
            180.0, nozzle_c=260.0, fan_pct=10.0, flow=1.0, bed_c=110.0, layer_time_s=2.4, z_next_mm=32.0
        )
        t_hot = pred.predict_next(
            180.0, nozzle_c=270.0, fan_pct=10.0, flow=1.0, bed_c=110.0, layer_time_s=2.4, z_next_mm=32.0
        )
        t_cool = pred.predict_next(
            180.0, nozzle_c=260.0, fan_pct=20.0, flow=1.0, bed_c=110.0, layer_time_s=2.4, z_next_mm=32.0
        )
        self.assertGreater(t_hot, t_base)
        self.assertLess(t_cool, t_base)


if __name__ == "__main__":
    unittest.main()
