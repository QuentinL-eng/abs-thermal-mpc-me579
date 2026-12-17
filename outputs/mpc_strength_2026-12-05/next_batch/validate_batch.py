#!/usr/bin/env python3
"""Independent check of every queue/ file against its base/ file.  python3 validate_batch.py

Per coupon: (1) SHA-256 equals batch_manifest.csv; (2) removing the inserted lines gives the base file
byte-for-byte (difflib: no deleted/changed lines); (3) every inserted line is M104/M106/M221/M220 with the
injector tag; (4) the injector's own replay() of the output equals the schedule (nozzle, fan*2.55, flow %,
speed %) on every scheduled layer, and equals the base state on all other layers; baseline files identical.
Writes validation_report.csv; exits non-zero on any failure.
"""
import csv, difflib, hashlib, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; MPC = HERE.parent
sys.path.insert(0, str(MPC))
import inject_schedule as inj

rows, bad = [], 0
for r in csv.DictReader(open(HERE / "batch_manifest.csv")):
    q = (HERE / r["gcode"]).read_bytes(); b = (HERE / "base" / Path(r["gcode"]).name).read_bytes()
    res = dict(specimen_id=r["specimen_id"], arm=r["arm"], sha_ok=hashlib.sha256(q).hexdigest() == r["sha256"])
    ql, bl = q.decode().splitlines(keepends=True), b.decode().splitlines(keepends=True)
    ops = difflib.SequenceMatcher(None, bl, ql, autojunk=False).get_opcodes()
    ins = [l for t, i1, i2, j1, j2 in ops if t == "insert" for l in ql[j1:j2]]
    res["only_inserts"] = all(t in ("equal", "insert") for t, *_ in ops)
    res["n_inserted"] = len(ins)
    res["inserts_allowed"] = all(re.match(r"(M104|M106|M221|M220) S[\d.]+ ; MPC schedule layer \d+\n$", l) for l in ins)
    res["sid_in_file"] = r["specimen_id"] in q.decode()
    if r["arm"] == "baseline":
        res["replay_ok"] = q == b
    else:
        s = pd.read_csv(MPC / r["schedule"]).sort_values("layer"); rows_ = {int(x.layer): x for x in s.itertuples()}
        eff, base_eff = inj.replay(ql), inj.replay(bl)
        first, last = int(s.layer.min()), int(s.layer.max()); ok = True
        for z in range(first, last + 2):
            x = rows_[max(k for k in rows_ if k <= z)]
            want = {"M104": str(int(round(x.nozzle_c))), "M106": f"{x.fan_pct * 2.55:.1f}",
                    "M221": str(int(round(x.flow * 100))), "M220": str(int(round(getattr(x, "speed_pct", 100))))}
            if eff.get(z) != want: ok = False; print("mismatch", r["specimen_id"], z, eff.get(z), want)
        for z in base_eff:
            if (z < first or z > last + 2) and z in eff and eff[z] != base_eff[z]:
                ok = False; print("outside-window change", r["specimen_id"], z)
        res["replay_ok"] = ok
        res["flow_pct_on_gauge"] = eff[first]["M221"]
    res["PASS"] = all(v for k, v in res.items() if k in ("sha_ok", "only_inserts", "inserts_allowed", "sid_in_file", "replay_ok"))
    bad += not res["PASS"]; rows.append(res)
df = pd.DataFrame(rows); df.to_csv(HERE / "validation_report.csv", index=False); print(df.to_string(index=False))
print("ALL PASS" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)
