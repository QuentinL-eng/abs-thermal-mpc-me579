#!/usr/bin/env python3
"""Generate batch B20261207D (labels 230-249, 253, 254; 22 coupons) for the OctoPrint queue.

Same pipeline as print_batch/make_claude_batch.py (B20261206C), unchanged in substance:
  1. every coupon is built as an UNMODIFIED BASELINE file by the B20261119A generator
     (make_batch.build: numbered STL -> PrusaSlicer, validated config, bed 110 -> camera stops -> end block),
     checked by make_batch.verify;
  2. arms other than baseline get their schedule written in by ../inject_schedule.py (unmodified, called
     as a subprocess; its refusals stop the script), which replays the output and checks it.

Labels: 3-digit numbers that all contain a 3 or a 4. On the seven-segment label font a 3 or 4 has no
valid 180-degree reading, so no label can be read upside down as another coupon (101-116, 81-96, 1-77,
or another label in this batch). 3-digit labels use number_specimen's smaller 3-digit font (as 101-116).

Run (needs the specimen venv for STL numbering + PrusaSlicer):
  ../../../Reinforcement_Learning_Overhang/.venv-specimen/bin/python make_next_batch.py          # bases
  python3 make_next_batch.py --inject                                                            # schedules
"""
import argparse, csv, hashlib, random, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MPC = HERE.parent
FARM = MPC.parent.parent / "Reinforcement_Learning_Overhang" / "specimen_farm"
BATCH = "B20261207D"
NUMBERS = list(range(230, 250)) + [253, 254]
SEED = 20261207

# Full 7 x 6 warm-interior grid of B20261119A (X = 36 column stays the supervisor's retry column).
COLS = [180, 159, 138, 117, 96, 75, 54]; ROWS = [135, 113, 91, 69, 47, 25]
SLOTS = [(x, y) for x in COLS for y in ROWS]
CAM_DX, CAM_DY = 24, 65

# Arms (all non-baseline arms at flow 1.10 so the controller contrast is not confounded with flow):
#   baseline   260 C / fan 10 / flow 1.00, uninjected (anchor to B20261206C and B20261119A)
#   bc110      schedule_best_constant.csv (256 / 12 / 1.10)             replicate of last batch
#   mpc110     schedule_mpc_nozzle_fan.csv (neck heating, flow 1.10)    replicate of current best
#   pc110      next_batch/schedule_push_constant.csv (constant, low fan, waist aimed at 202 C realised)
#   pm110      next_batch/schedule_push_mpc.csv (neck heating + waist aimed at 202 C realised, low fan)
SCHEDULE = {"bc110": MPC / "schedule_best_constant.csv", "mpc110": MPC / "schedule_mpc_nozzle_fan.csv",
            "pc110": HERE / "schedule_push_constant.csv", "pm110": HERE / "schedule_push_mpc.csv"}
FIRST = "pm110"   # coupon 1 (printed alone and inspected) carries the newest schedule
BLOCKS = [["baseline", "bc110", "mpc110", "pc110"],
          ["baseline", "bc110", "mpc110", "pc110", "pm110"],
          ["baseline", "bc110", "mpc110", "pc110", "pm110"],
          ["bc110", "mpc110", "pc110", "pm110"],
          ["mpc110", "pc110", "pm110"]]          # + FIRST in front = 22: 3 / 4 / 5 / 5 / 5


def plan():
    rng = random.Random(SEED)
    arms = [FIRST]
    for b in BLOCKS:
        b = list(b); rng.shuffle(b); arms += b
    assert len(arms) == len(NUMBERS)
    slots = list(SLOTS); rng.shuffle(slots)
    test = list(NUMBERS); random.Random(SEED + 1).shuffle(test)
    rows = []
    for i, (n, arm) in enumerate(zip(NUMBERS, arms)):
        rows.append(dict(print_order=i + 1, number=n, specimen_id=f"{BATCH}_T{n:03d}", arm=arm,
                         schedule=("" if arm == "baseline" else str(SCHEDULE[arm].relative_to(MPC))),
                         flow=(1.00 if arm == "baseline" else 1.10),
                         cx=slots[i][0], cy=slots[i][1], test_order=test.index(n) + 1))
    return rows, slots[len(NUMBERS):]


def slot_fn(mapping):
    def specimen_slot(n):
        cx, cy = mapping[n]
        return cx, cy, cx + CAM_DX, cy + CAM_DY, ROWS.index(cy), COLS.index(cx)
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
        mb.EXTRA_RANGES[n] = [(2.0, 2.8)]
    cfg = embedded_config(mb.BASELINE.read_text())
    for r in rows:
        spec = dict(number=r["number"], specimen_id=r["specimen_id"], condition="baseline",
                    nozzle_c=260, fan_pct=10, extrusion_multiplier=1.0)
        last = r["print_order"] == len(rows)
        path, count = mb.build(spec, last, cfg)
        errs = mb.verify(path, spec, count, last)
        print(r["specimen_id"], "base OK" if not errs else f"ERRORS {errs}", flush=True)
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
        r["gcode"] = f"queue/{out.name}"
        r["base_sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
        r["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        r["mpc_lines"] = sum("MPC schedule" in l for l in out.read_text().splitlines())
        print(f"{r['specimen_id']} {r['arm']:9s} {msg}")
    with open(HERE / "batch_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inject", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    rows, spare = plan()
    if a.plan:
        for r in rows: print(r)
        print("spare slots:", spare); return
    if a.inject:
        inject(rows); print("spare slots:", spare)
    else:
        build_base(rows)


if __name__ == "__main__":
    main()
