# Mid-print thermal control of ABS: code and data

Code and data for the ME 579 (AI in Manufacturing) final project: an infrared (IR) camera on a Prusa MK4S
print head, a thermal model of layer temperature, and a model predictive controller (MPC) that changes
nozzle temperature and fan speed layer by layer to strengthen the narrow necks of ASTM D638 Type V ABS
coupons printed upright. Quentin Lynch, December 2026.

## What is here

| Path | Contents |
|---|---|
| `outputs/final_report/` | Scripts that regenerate every figure, table and number in the report and poster (`make_report_figs.py`, `make_poster_figs.py`, `check_arx_holdout.py`), the report and poster builders, and `figs/` (figures, `numbers.json`, `holdout.json`, `load_curves_relative.csv`) |
| `outputs/piece1_thermal_predictor/` | IR frame dataset for the 66 training coupons (`thermal_frames_dataset.csv`), the ARX model (`thermal_predictor_model.json`), leave-one-coupon-out metrics (`cv_metrics.csv`), and the image-network evaluation on 7 held-out coupons |
| `Reinforcement_Learning_Overhang/specimen_farm/thermal_predictor/` | Training code for the ARX and the image networks |
| `outputs/mpc_strength_2026-12-05/` | MPC design (`mpc_strength.py`), the schedules, the G-code injector, and the two validation batches: G-code (`base/`, `queue/`), batch manifests, predicted profiles, and the IR captures of each printed coupon (`thermal_captures/`) |
| `outputs/tensile_MPC2/analysis/` | Per-coupon bend-test results (`per_coupon_results.csv`), arm summaries and contrasts |

## Reproduce the numbers

Python 3 with NumPy, pandas, SciPy, scikit-learn and Matplotlib. From `outputs/final_report/`:

```
python3 make_report_figs.py     # figures, figs/numbers.json (every interval quoted in the report)
python3 make_poster_figs.py     # poster figures
python3 check_arx_holdout.py    # ARX on the 59/7 split -> figs/holdout.json
```

`make_report_figs.py` and `make_poster_figs.py` read the per-coupon table and the IR captures in this repository.
Intervals are Welch two-sample t intervals on the percent difference of means.
`build_report.py` and `build_poster.py` need the course Word and PowerPoint templates (path as the first argument).

## Data notes

* The bend test measures load on an uncalibrated channel, so results are given as percentages of the Default
  mean. Absolute N and mJ values in the report are estimates.
* The raw bend-test logs and the script that reduces them to `per_coupon_results.csv` are not in this repository;
  they are available on request. The reduced table and the relative load curves (`figs/load_curves_relative.csv`)
  are.
* Webcam frames and trained network weights are omitted for size. Coupons T312 to T319 were printed but not tested and are excluded.
* Raw files are provided as received, with the exclusions listed in the report.
