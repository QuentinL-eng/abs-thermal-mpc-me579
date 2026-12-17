"""ARX fit on the 59 training coupons of the control split, scored one step ahead on the 7 held-out coupons.
Writes figs/holdout.json. Needs the thermal_predictor scripts (Reinforcement_Learning_Overhang/...)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Reinforcement_Learning_Overhang/specimen_farm/thermal_predictor"))
import train_thermal_predictor as t  # noqa: E402

D = ROOT / "outputs/piece1_thermal_predictor"
df = pd.read_csv(D / "thermal_frames_dataset.csv")
split = json.loads((D / "control_holdout_split.json").read_text())
seqs = t.prepare_specimen_sequences(df)
tr = [s for s in split["train_specimens"] if s in seqs]
te = [s for s in split["control_specimens"] if s in seqs]
m = t.fit_state_space_arx(seqs, tr, with_interactions=False, l2_reg=0.5)
yt, ya, yp = [], [], []
for sid in te:
    g = seqs[sid]
    T = g["T_top9_roi"].to_numpy(float)
    s = np.where(g["is_settled"].to_numpy(bool))[0]
    for i0, i1 in zip(s[:-1], s[1:]):
        if i1 - i0 == 1:
            yt.append(T[i1]); yp.append(T[i0])
            ya.append(float(t.rollout_state_space(m, g, int(i0), int(i1), T[i0])[-1]))
yt, ya, yp = map(np.array, (yt, ya, yp))
sc = lambda y, p: dict(n=int(len(y)), rmse=float(np.sqrt(np.mean((p - y) ** 2))),  # noqa: E731
                       r2=float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)))
out = dict(n_train=len(tr), n_test=len(te), arx=sc(yt, ya), persistence=sc(yt, yp))
(Path(__file__).parent / "figs/holdout.json").write_text(json.dumps(out, indent=1))
print(out)
