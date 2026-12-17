#!/usr/bin/env python3
"""Generate extension batch B20261207E (labels 300-319; 20 coupons) filling the 20 remaining bed slots.

Uses the exact same sanctioned pipeline as next_batch/make_next_batch.py:
  1. Unmodified baseline G-code via B20261119A make_batch.build + make_batch.verify;
  2. Schedule injection via unmodified ../inject_schedule.py subprocess + replay check.

Labels 300-319 all start with '3' (no valid 180-deg reading on 7-segment fonts; disjoint from all prior batches).
Slots = the exact 20 unused warm-interior slots left by B20261207D (zero overlap; X=36 retry column untouched).
"""
import argparse, csv, hashlib, random, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MPC = HERE.parent
NB_D = MPC / "next_batch"
FARM = MPC.parent.parent / "Reinforcement_Learning_Overhang" / "specimen_farm"
BATCH = "B20261207E"
NUMBERS = list(range(300, 320))
SEED = 2026120702

COLS = [180, 159, 138, 117, 96, 75, 54]
ROWS = [135, 113, 91, 69, 47, 25]
ALL_SLOTS = [(x, y) for x in COLS for y in ROWS]
CAM_DX, CAM_DY = 24, 65

SCHEDULE = {
    "fz_opt": HERE / "schedule_fz_opt.csv",
    "fz_asym": HERE / "schedule_fz_asym.csv",
    "pm110": NB_D / "schedule_push_mpc.csv",
}

# 4 interleaved 5-coupon blocks = 20 coupons: 8 fz_opt, 8 fz_asym, 2 pm110 (bridge), 2 baseline (bridge)
BLOCKS = [
    ["fz_opt", "fz_asym", "fz_opt", "fz_asym", "pm110"],
    ["fz_opt", "fz_asym", "fz_opt", "fz_asym", "baseline"],
    ["fz_opt", "fz_asym", "fz_opt", "fz_asym", "pm110"],
    ["fz_opt", "fz_asym", "fz_opt", "fz_asym", "baseline"],
]


def get_spare_slots():
    used_d = {(int(r["cx"]), int(r["cy"])) for r in csv.DictReader(open(NB_D / "batch_manifest.csv"))}
    spare = [s for s in ALL_SLOTS if s not in used_d]
    assert len(used_d) == 22 and len(spare) == 20, f"Expected 22 used + 20 spare, got {len(used_d)} + {len(spare)}"
    return spare


def plan():
    rng = random.Random(SEED)
    arms = []
    for b in BLOCKS:
        b = list(b)
        rng.shuffle(b)
        arms += b
    assert len(arms) == len(NUMBERS) == 20
    slots = get_spare_slots()
    rng.shuffle(slots)
    test = list(NUMBERS)
    random.Random(SEED + 1).shuffle(test)
    rows = []
    for i, (n, arm) in enumerate(zip(NUMBERS, arms)):
        rows.append(dict(
            print_order=i + 1,
            number=n,
            specimen_id=f"{BATCH}_T{n:03d}",
            arm=arm,
            schedule=("" if arm == "baseline" else str(SCHEDULE[arm].relative_to(MPC))),
            flow=(1.00 if arm == "baseline" else 1.10),
            cx=slots[i][0],
            cy=slots[i][1],
            test_order=test.index(n) + 1,
        ))
    return rows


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
    mb.OUT = HERE / "base"
    mb.OUT.mkdir(exist_ok=True)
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
        print(r["specimen_id"], f"slot=({r['cx']},{r['cy']})", "base OK" if not errs else f"ERRORS {errs}", flush=True)
        if errs:
            sys.exit(1)


def inject(rows):
    q = HERE / "queue"
    q.mkdir(exist_ok=True)
    for r in rows:
        base = HERE / "base" / f"{r['specimen_id']}.gcode"
        out = q / base.name
        if r["arm"] == "baseline":
            shutil.copyfile(base, out)
            msg = "copied unchanged"
        else:
            res = subprocess.run(
                [sys.executable, str(MPC / "inject_schedule.py"), str(base), str(SCHEDULE[r["arm"]]), str(out)],
                capture_output=True, text=True,
            )
            if res.returncode:
                sys.exit(f"{r['specimen_id']}: {res.stdout}{res.stderr}")
            msg = res.stdout.splitlines()[0]
        r["gcode"] = f"queue/{out.name}"
        r["base_sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
        r["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        r["mpc_lines"] = sum("MPC schedule" in l for l in out.read_text().splitlines())
        print(f"{r['specimen_id']} {r['arm']:9s} slot=({r['cx']:3d},{r['cy']:3d}) {msg}")
    with open(HERE / "batch_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    rows = plan()
    if a.plan:
        for r in rows:
            print(r)
        return
    if a.inject:
        inject(rows)
    else:
        build_base(rows)


if __name__ == "__main__":
    main()
