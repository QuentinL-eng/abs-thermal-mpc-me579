#!/usr/bin/env python3
"""Generate Claude's 16-coupon validation batch B20261206C (T101-T116), ready for the OctoPrint queue.

Every coupon is first built by the SAME generator as batch B20261119A (make_batch.build: numbered STL ->
PrusaSlicer with the validated baseline config at bed 110 -> camera stops -> supervised end block), as a
BASELINE file. Arms 2/3 then get their schedule written in by inject_schedule.py (only M104/M106/M221/M220
lines are added, layers 73-225). All files are checked with make_batch.verify and the injector's replay.

Run from anywhere (needs the specimen venv for STL numbering + PrusaSlicer):
  ../../../Reinforcement_Learning_Overhang/.venv-specimen/bin/python make_claude_batch.py
then
  python3 make_claude_batch.py --inject
"""
import argparse, csv, hashlib, random, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MPC = HERE.parent
FARM = MPC.parent.parent / "Reinforcement_Learning_Overhang" / "specimen_farm"
BATCH = "B20261206C"
NUMBERS = list(range(101, 117))
SEED = 20261206

# Bed slots (same 21 x 22 mm grid as B20261119A, warm interior). Claude: the three right-hand columns
# X = 180/159/138 (18 slots: 16 used + 2 spare). Gemini should use X = 117/96/75/54; X = 36 stays the
# supervisor's retry column. Change here and regenerate if the bed split is decided differently.
SLOTS = [(x, y) for x in (180, 159, 138) for y in (135, 113, 91, 69, 47, 25)]
CAM_DX, CAM_DY = 24, 65

# Arms: 4 baseline, 6 best-constant, 6 MPC in 4 randomised blocks of 4.
BLOCKS = [["baseline", "best_constant", "best_constant", "mpc"], ["baseline", "best_constant", "mpc", "mpc"],
          ["baseline", "best_constant", "best_constant", "mpc"], ["baseline", "best_constant", "mpc", "mpc"]]
SCHEDULE = {"best_constant": MPC / "schedule_best_constant.csv", "mpc": MPC / "schedule_mpc_nozzle_fan.csv"}


def plan():
    rng = random.Random(SEED)
    arms = []
    for b in BLOCKS:
        b = list(b); rng.shuffle(b); arms += b
    slots = list(SLOTS); rng.shuffle(slots)
    test = list(NUMBERS); random.Random(SEED + 1).shuffle(test)
    rows = []
    for i, (n, arm) in enumerate(zip(NUMBERS, arms)):
        rows.append(dict(print_order=i + 1, number=n, specimen_id=f"{BATCH}_T{n:03d}", arm=arm,
                         block=i // 4 + 1, cx=slots[i][0], cy=slots[i][1], test_order=test.index(n) + 1))
    return rows, slots[16:]


def slot_fn(mapping):
    def specimen_slot(n):
        cx, cy = mapping[n]
        col = [180, 159, 138, 117, 96, 75, 54].index(cx); row = [135, 113, 91, 69, 47, 25].index(cy)
        return cx, cy, cx + CAM_DX, cy + CAM_DY, row, col
    return specimen_slot


def build_base(rows):
    sys.path.insert(0, str(FARM))
    import make_batch as mb
    from make_specimen_gcode import embedded_config
    mapping = {r["number"]: (r["cx"], r["cy"]) for r in rows}
    mb.specimen_slot = slot_fn(mapping)
    mb.OUT = HERE / "base"; mb.OUT.mkdir(exist_ok=True)
    mb.BATCH = BATCH
    for n in NUMBERS:
        mb.EXTRA_RANGES[n] = [(2.0, 2.8)]            # early detachment stops, as in T009-T077
    cfg = embedded_config(mb.BASELINE.read_text())
    for r in rows:
        spec = dict(number=r["number"], specimen_id=r["specimen_id"], condition="baseline",
                    nozzle_c=260, fan_pct=10, extrusion_multiplier=1.0)
        last = r["print_order"] == len(rows)
        path, count = mb.build(spec, last, cfg)
        errs = mb.verify(path, spec, count, last)
        print(r["specimen_id"], r["arm"], "base OK" if not errs else f"ERRORS {errs}", flush=True)
        if errs: sys.exit(1)


def inject(rows):
    q = HERE / "queue"; q.mkdir(exist_ok=True)
    for r in rows:
        base = HERE / "base" / f"{r['specimen_id']}.gcode"; out = q / base.name
        if r["arm"] == "baseline":
            shutil.copyfile(base, out); msg = "copied unchanged"
        else:
            res = subprocess.run([sys.executable, str(MPC / "inject_schedule.py"), str(base), str(SCHEDULE[r["arm"]]), str(out)],
                                 capture_output=True, text=True)
            if res.returncode: sys.exit(f"{r['specimen_id']}: {res.stdout}{res.stderr}")
            msg = res.stdout.splitlines()[0]
        r["gcode"] = f"queue/{out.name}"; r["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        r["mpc_lines"] = sum("MPC schedule" in l for l in out.read_text().splitlines())
        print(f"{r['specimen_id']} {r['arm']:13s} {msg}")
    with open(HERE / "batch_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inject", action="store_true")
    a = ap.parse_args()
    rows, spare = plan()
    if a.inject:
        inject(rows); print("spare slots:", spare)
    else:
        build_base(rows)


if __name__ == "__main__":
    main()
