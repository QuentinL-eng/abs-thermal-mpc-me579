# ME579 final report and poster (2026-12-17)

| File | What |
|---|---|
| `ME579_Final_Report.docx` | Report on the course template (cover, 7 sections, references). Main text is about 7.4 pages in a LibreOffice render; the limit is 8. |
| `ME579_Final_Report.pdf` | LibreOffice render of the above. Export from Word for the final PDF. |
| `ME579_Poster.pptx` / `.pdf` | Poster on the template (48 x 36 in, shapes, logo and layout untouched). PDF is a LibreOffice render; export from PowerPoint for true Arial. |

## To fill in before submitting
1. Poster title block: `Group [#]`. Report: nothing else on the cover is open.
2. Report section 7: link is filled in (https://github.com/QuentinL-eng/abs-thermal-mpc-me579). The repository copy lives in `../github_repo`; the raw bend-test logs are deliberately not in it.

## Rebuild
Needs Python 3 with numpy, pandas, scipy, matplotlib; `python-docx` and `python-pptx` for the two builders.

```
python3 -I make_report_figs.py     # figs/*.png, figs/numbers.json, figs/profiles.csv
python3 -I make_poster_figs.py     # figs/poster_*.png
python3 -I make_poster_irgrid.py   # figs/ir_grid_poster.png (round-1 IR frames)
python3 check_arx_holdout.py       # figs/holdout.json (ARX on the 59/7 split)
python3 build_report.py            # ME579_Final_Report.docx (template path: argv[1])
python3 build_poster.py            # ME579_Poster.pptx       (template path: argv[1])
```
`figs/ir_grid.png` is a copy of `../final_presentation/figs_white/ir_grid.png`.
Every number in the report text is computed from `figs/numbers.json` or the CSVs it reads
(`../tensile_MPC2/analysis/per_coupon_results.csv`, `arm_summary.csv`, `../piece1_thermal_predictor/cv_metrics.csv`).

## Source of the main numbers
* Model comparison: `cv_metrics.csv` (leave-one-coupon-out whole-coupon error: ARX 6.4, ridge 6.7, trees 9.3, persistence 37.3 °C).
* Image network (2D CNN, V3 ensemble): 2.78 °C RMSE, R² 0.99 one step ahead on 441 frames of the 7 held-out coupons (`../piece1_thermal_predictor/lenovo_v3_control_eval_report.json`, `control_set_all_frames_known_dt`). It is **not** the model the MPC used. The ARX on the same 59/7 split: `check_arx_holdout.py` -> `figs/holdout.json` (5.1 °C, R² 0.94 on 99 settled steps).
* The deck's "R² = 0.975" and "model within 3.7 °C of the camera" are not in any file here and are not used in the report or poster.
* Round-2 contrasts: Welch 95 % intervals on percent difference of means, same method as `tensile_MPC2/analysis/REPORT.md`.
* `figs/profiles.csv` (round-2 camera vs. model profiles) is still written but no longer shown in the report or poster.
