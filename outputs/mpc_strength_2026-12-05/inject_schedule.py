#!/usr/bin/env python3
"""Write an MPC (or constant) layer schedule into a sliced, instrumented B20261119A-style coupon G-code.

    python3 inject_schedule.py BASE.gcode schedule.csv OUT.gcode [--allow-speed]

BASE must be a BASELINE coupon file from the batch generator (260 C, fan 10 %, extrusion_multiplier 1,
bed 110 C), e.g. specimen_farm/trial/B20261119A/batch2/B20261119A_T069.gcode re-made for a new ID.
The tool refuses anything else, because flow is applied with M221 and would stack on a slicer multiplier.

At each ';LAYER_CHANGE' / ';Z:' (layer = round(Z/0.2)) it inserts, only when the value changes:
    M104 S<nozzle> (no wait)   M106 S<fan*2.55>   M221 S<flow %>   M220 S<speed %>
Schedules from mpc_strength.py start with 10 'pre' rows (20 layers below the gauge) holding the
preconditioning setting the MPC assumed (ARX pole 0.783 per 2 layers -> <10 % of the step remains).
A schedule without 'pre' rows gets its first row applied 20 layers early instead.
After the last gauge layer it restores 260 C / original fan / M221 S100 / M220 S100.

Checks: input file settings, schedule ranges and layer spacing, output = input + inserted lines only,
and a replay of the output confirming the effective state on every gauge layer matches the schedule.
Exits non-zero (and writes nothing) on any failure.
"""
import argparse, re, sys
from pathlib import Path

import pandas as pd

PRE_LAYERS = 20
LIMITS = {"nozzle_c": (230, 280), "fan_pct": (5, 20), "flow": (0.90, 1.10), "speed_pct": (100, 150)}
EXPECT = {"temperature": "260", "extrusion_multiplier": "1", "bed_temperature": "110", "max_fan_speed": "10",
          "min_fan_speed": "10"}
TAG = " ; MPC schedule layer "


def fail(msg):
    sys.exit(f"REFUSED: {msg}")


def config(lines):
    cfg = {}
    for l in lines:
        m = re.match(r"; (\w+) = (.*)$", l.rstrip("\n"))
        if m: cfg[m.group(1)] = m.group(2)
    return cfg


def replay(lines):
    """Effective (M104, M106, M221, M220) state at the start of each layer (after its ;Z: line block)."""
    st = {"M104": None, "M106": None, "M221": "100", "M220": "100"}; per_layer = {}; layer = None
    for l in lines:
        code = l.split(";")[0].strip()
        if l.startswith(";Z:"):
            if layer is not None: per_layer[layer] = dict(st_layer)
            layer = round(float(l[3:]) / 0.2); st_layer = None
        m = re.match(r"(M104|M106|M221|M220) S(\d+(?:\.\d+)?)$", code)
        if m and not re.match(r"M104 T0", code): st[m.group(1)] = m.group(2)
        if code == "M107": st["M106"] = "0"
        if layer is not None and st_layer is None and (l.startswith("G1") or l.startswith(";TYPE")):
            st_layer = dict(st)                      # state when the layer starts extruding
    return per_layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gcode"); ap.add_argument("schedule"); ap.add_argument("out")
    ap.add_argument("--allow-speed", action="store_true", help="permit speed_pct != 100 (unvalidated actuator)")
    a = ap.parse_args()

    text = Path(a.gcode).read_text().splitlines(keepends=True)
    cfg = config(text)
    for k, v in EXPECT.items():
        if cfg.get(k) != v: fail(f"base G-code {k} = {cfg.get(k)!r}, expected {v!r} (use an unmodified baseline coupon file)")
    if any(TAG in l for l in text): fail("base G-code already contains an MPC schedule")
    s = pd.read_csv(a.schedule).sort_values("layer")
    if "speed_pct" not in s: s["speed_pct"] = 100
    for c, (lo, hi) in LIMITS.items():
        if s[c].min() < lo - 1e-9 or s[c].max() > hi + 1e-9: fail(f"schedule {c} outside [{lo}, {hi}]")
    if (s.speed_pct != 100).any() and not a.allow_speed: fail("schedule changes print speed; pass --allow-speed deliberately")
    if not (s.layer.diff().dropna() == 2).all(): fail("schedule layers must be consecutive 2-layer steps")
    first, last = int(s.layer.min()), int(s.layer.max())
    rows = {int(r.layer): r for r in s.itertuples()}
    global PRE_LAYERS
    if "phase" in s and (s.phase == "pre").any():
        PRE_LAYERS = 0                                   # schedule carries its own preconditioning rows
    zline = {round(float(l[3:]) / 0.2): i for i, l in enumerate(text) if l.startswith(";Z:")}
    if (first - PRE_LAYERS) not in zline or (last + 2) not in zline: fail("gauge layers missing from the G-code")
    i0, i1 = zline[first - PRE_LAYERS], zline[last + 2]
    in_win = [l for l in text[i0:i1] if re.match(r"M10[67]|M104 S|M109 S|M221|M220", l)]
    if in_win: fail(f"slicer changes fan/temp/flow/speed inside the scheduled layers: {in_win[:3]}")
    fan_set = [l for l in text[:i0] if re.match(r"M106 S|M107", l)]
    if not fan_set or not fan_set[-1].startswith("M106 S"): fail(f"part fan not on before the schedule window: {fan_set[-2:]}")
    orig_fan = fan_set[-1].split()[1][1:]
    layers_in_file = {round(float(l[3:]) / 0.2) for l in text if l.startswith(";Z:")}
    if not set(range(first - PRE_LAYERS, last + 2)) <= layers_in_file: fail("gauge layers missing from the G-code")

    def cmds(r):
        return {"M104": f"M104 S{int(round(r.nozzle_c))}", "M106": f"M106 S{r.fan_pct * 2.55:.1f}",
                "M221": f"M221 S{int(round(r.flow * 100))}", "M220": f"M220 S{int(round(r.speed_pct))}"}
    restore = {"M104": f"M104 S{cfg['temperature']}", "M106": f"M106 S{orig_fan}", "M221": "M221 S100", "M220": "M220 S100"}

    out, cur, active, expected = [], {}, False, {}
    for l in text:
        out.append(l)
        if not l.startswith(";Z:"): continue
        layer = round(float(l[3:]) / 0.2)
        if first - PRE_LAYERS <= layer <= last + 1:
            r = rows[max([k for k in rows if k <= max(layer, first)])]
            want, active = cmds(r), True
        elif active and layer > last + 1:
            want, active = restore, False
        else:
            continue
        expected[layer] = {k: v.split()[1][1:] for k, v in want.items()}
        for k, c in want.items():
            if cur.get(k) != c:
                out.append(f"{c}{TAG}{layer}\n"); cur[k] = c

    # ---- verification ----
    stripped = [l for l in out if TAG not in l]
    if stripped != text: fail("internal: output differs from input by more than inserted lines")
    eff = replay(out)
    bad = [(z, expected[z], eff.get(z)) for z in expected if eff.get(z) != expected[z]]
    if bad: fail(f"replay mismatch on {len(bad)} layers, first: {bad[0]}")
    base_eff = replay(text)
    outside = [z for z in base_eff if z not in expected and z > first and eff[z] != base_eff[z]]
    if outside: fail(f"state changed outside the schedule window on layers {outside[:5]}")

    Path(a.out).write_text("".join(out))
    n = sum(TAG in l for l in out)
    print(f"OK: {n} commands inserted, layers {first - PRE_LAYERS}..{last + 1} scheduled, restored at {last + 2}.")
    print(f"    nozzle {s.nozzle_c.min():.0f}-{s.nozzle_c.max():.0f} C, fan {s.fan_pct.min():.0f}-{s.fan_pct.max():.0f} %, "
          f"flow {s.flow.min():.2f}-{s.flow.max():.2f}, speed {s.speed_pct.min():.0f}-{s.speed_pct.max():.0f} %")
    print(f"    replay verified on {len(expected)} layers; all other layers unchanged -> {a.out}")


if __name__ == "__main__":
    main()
