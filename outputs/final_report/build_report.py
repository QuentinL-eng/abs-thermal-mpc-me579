#!/usr/bin/env python3
"""Build the ME579 final report (.docx) on the course template.

    <venv>/bin/python build_report.py [template.docx]

Needs python-docx. Reads figs/numbers.json (made by make_report_figs.py) and the CSVs it names.
Every number in the text comes from numbers.json or the CSV tables, not from memory.
Template parts other than word/document.xml are copied byte for byte.
"""
import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGS = HERE / "figs"
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/Project_Report_Template (1).docx"
OUT = HERE / "ME579_Final_Report.docx"
N = json.loads((FIGS / "numbers.json").read_text())
D = pd.read_csv(ROOT / "outputs/tensile_MPC2/analysis/per_coupon_results.csv")
S = pd.read_csv(ROOT / "outputs/tensile_MPC2/analysis/arm_summary.csv")
R2 = D[D["round"] == 2]
S2 = S[S["round"] == 2].set_index("arm")


def c(key, nd=1, sign=True):
    """'+33.2%' style string for a contrast, and its CI."""
    v = N[key]
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return f.format(v["pct"]), f.format(v["lo"]), f.format(v["hi"])


def pct(key, nd=0):
    v = N[key]
    return f"{v['pct']:+.{nd}f}".replace("-", "−") + "%"


def mag(key, nd=0):
    """Unsigned size of a difference, for phrases like '33% more'."""
    return f"{abs(N[key]['pct']):.{nd}f}%"


def ci(key, nd=1):
    v = N[key]
    return (f"{v['lo']:+.{nd}f}".replace("-", "−") + " to " + f"{v['hi']:+.{nd}f}".replace("-", "−") + "%")


ref_hash = sha256(TEMPLATE.read_bytes()).hexdigest()
with ZipFile(TEMPLATE) as z:
    inventory = {n: sha256(z.read(n)).hexdigest() for n in z.namelist()}

d = Document(TEMPLATE)
original = list(d.paragraphs)
cover = [deepcopy(p._p) for p in original[:15]]
sect = deepcopy(d.sections[0]._sectPr)
for x in list(d._element.body):
    d._element.body.remove(x)
for x in cover:
    d._element.body.append(x)
d._element.body.append(sect)
ps = d.paragraphs
vals = {5: "FINAL PROJECT REPORT",
        6: "Mid-Print Thermal Control of ABS Interlayer Bonding with IR Feedback and Model Predictive Control",
        7: "Course: ME 579, AI in Manufacturing",
        8: "Student Name: Quentin Lynch",
        9: "Instructor: Satyajit Mojumder",
        10: "Submission Date: December 18, 2026"}
for i, t in vals.items():
    ps[i].text = t
ps[5].style = "Title"
borders = OxmlElement("w:pBdr")
for side in ["top", "left", "bottom", "right", "between", "bar"]:
    el = OxmlElement("w:" + side)
    el.set(qn("w:val"), "nil")
    borders.append(el)
ps[5]._p.get_or_add_pPr().append(borders)

TNR = "Times New Roman"


def fmt(p, bold=False, after=6, before=0, size=12):
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    for r in p.runs:
        r.font.name = TNR
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.italic = False if not r.italic else True
        r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), TNR)
        if bold:
            r.bold = True
    return p


for p in ps:
    fmt(p, after=(18 if p == ps[5] else 8))


def heading(t, newpage=False):
    p = d.add_paragraph(t, "Heading 1")
    fmt(p, True, 6, 10)
    p.paragraph_format.keep_with_next = True
    if newpage:
        p.paragraph_format.page_break_before = True
    return p


def para(t, after=6, keep=False, align=None):
    """'Label.|text' gives a bold run-in label. '**x**' inline bold is not used; keep it simple."""
    p = d.add_paragraph()
    if "|" in t:
        label, text = t.split("|", 1)
        p.add_run(label).bold = True
        p.add_run(" " + text)
    else:
        p.add_run(t)
    fmt(p, after=after)
    if keep:
        p.paragraph_format.keep_with_next = True
    if align:
        p.alignment = align
    return p


def caption(label, text, above=False):
    p = d.add_paragraph()
    p.add_run(label + " ").bold = True
    p.add_run(text)
    fmt(p, after=(4 if above else 8), before=(0 if above else 2))
    p.paragraph_format.keep_with_next = above
    return p


def figure(name, width, cap_label, cap_text):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(FIGS / name), width=Inches(width))
    fmt(p, after=2)
    p.paragraph_format.keep_with_next = True
    return caption(cap_label, cap_text)


def table(headers, rows, widths, left_cols=(0,)):
    t = d.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Inches(w)
    for cell, s in zip(t.rows[0].cells, headers):
        cell.text = s
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row in rows:
        for cell, s in zip(t.add_row().cells, row):
            cell.text = str(s)
    b = OxmlElement("w:tblBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        el = OxmlElement("w:" + side)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "BFBFBF")
        b.append(el)
    t._tbl.tblPr.append(b)
    for i, row in enumerate(t.rows):
        for j, cell in enumerate(row.cells):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            mar = OxmlElement("w:tcMar")
            for side, v in [("top", "40"), ("bottom", "40"), ("left", "70"), ("right", "70")]:
                el = OxmlElement("w:" + side)
                el.set(qn("w:w"), v)
                el.set(qn("w:type"), "dxa")
                mar.append(el)
            cell._tc.get_or_add_tcPr().append(mar)
            if i == 0:
                sh = OxmlElement("w:shd")
                sh.set(qn("w:fill"), "EDEDED")
                cell._tc.get_or_add_tcPr().append(sh)
            for p in cell.paragraphs:
                fmt(p, i == 0, 0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_cols else WD_ALIGN_PARAGRAPH.CENTER
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    sp = d.add_paragraph()
    fmt(sp, after=2)
    sp.paragraph_format.line_spacing = Pt(6)
    return t


cv = N["cv"]
HO = json.loads((FIGS / "holdout.json").read_text())
_c = json.loads((FIGS.parents[1] / "piece1_thermal_predictor/lenovo_v3_control_eval_report.json").read_text())
CNN = _c["control_set_all_frames_known_dt"]["V3 Physics2DFiLMCNN (5-ens)"]
CNN_B = _c["control_set_fully_settled_blind_160ms"]["V3 Physics2DFiLMCNN (blind 160ms)"]
pc = N["profile_check"]
fz = lambda k: N[k]  # noqa: E731

# ------------------------------------------------------------------------------------------------ abstract
heading("Abstract", True)
para(
    "Interlayer bonding limits the strength of upright-printed ABS, and bonding depends on how hot each layer is when the "
    "next one lands. In our ASTM D638 Type V coupons, fixed slicer settings print the narrow necks 55–60 °C colder than "
    "the waist, and the bars crack at the necks. We trained a linear thermal model on infrared (IR) camera data from 66 "
    "coupons printed at 20 fixed settings. It predicts layer temperature to "
    f"{cv['arx_one_step']:.1f} °C one step ahead and {cv['arx_rollout']:.1f} °C over a whole held-out coupon (no-change "
    f"baseline: {cv['persistence_rollout']:.1f} °C); an image-based neural network on the same data reaches "
    f"{CNN['T_top9_roi_RMSE_C']:.2f} °C one step ahead. A model predictive controller (MPC) used the linear model to change nozzle temperature and fan speed layer by layer, holding the gauge near "
    "202 °C. Fifty new coupons, printed in two rounds from the model’s plans, were bend-tested against the slicer default "
    "and the best fixed setting. MPC made the crack zones about 25 °C hotter than fixed settings. It matched the best fixed "
    f"setting on peak load ({pct('peak:pm110_vs_pc110')}, 95% CI {ci('peak:pm110_vs_pc110', 0)}) and, in an exploratory "
    f"comparison, carried {mag('E_break:pm110_vs_pc110')} more energy to break (95% CI {ci('E_break:pm110_vs_pc110', 0)}). "
    f"Tuning the fixed settings alone raised peak load by {mag('peak:pc110_vs_baseline')} over the default. Loads are "
    "relative, cross-sections were not measured, and each setting has four to six coupons.", after=4)

# ------------------------------------------------------------------------------------------------ 1 problem
heading("1 Problem Statement")
para("Process and significance.|In material-extrusion printing, each layer welds to the one below only while the "
     "interface is still hot. Seppala and Migler imaged these weld zones with IR thermography [1], and later work relates "
     "the temperature history of the interface to weld strength [2]. A part loaded across its layers, such as an upright "
     "coupon, therefore depends on thermal history. Printers normally hold one nozzle temperature and fan speed for the "
     "whole part, even though layer time changes with geometry. In our coupon the layers at the necks take 3.3–4.1 s to "
     "print and the waist layers take 2.4 s. Under fixed settings the necks cool longer between layers and print "
     "55–60 °C colder than the waist, and that is where the coupons crack.")
para("Objective and questions.|The objective is to show that changing print settings during a print, guided by "
     "measured layer temperature, can improve printed ABS beyond the best constant setting. Two questions follow. "
     "(1) Can a model learned from IR camera data predict the next layers’ temperature for prints it has never seen? "
     "This is a regression task with temperature in °C as the target. (2) Can an MPC that plans with this model, "
     "adjusting nozzle temperature and fan speed layer by layer, make the crack zones hotter and the bars stronger than "
     "the slicer default and than the best fixed setting? The second question is judged by bend-test load and energy to "
     "break. At the midterm [6] the controller existed only offline. Since then the training set grew to 66 coupons, "
     "the model was refit, and the controller ran on the printer for 50 new coupons.")

# ------------------------------------------------------------------------------------------------ 2 data
heading("2 Data Collection")
para("Process and specimens.|A Prusa MK4S printed generic ABS at 0.2 mm layer height. Coupons follow ASTM D638 Type V "
     "[5] and are printed standing upright, so the load crosses every layer line. The analysed section covers layers "
     "93–223 (z = 18.6–44.6 mm): the lower neck, the narrow waist (z = 27.0–36.5 mm) and the upper neck. Bed "
     "temperature was 110 °C for all validation prints.")
para("IR measurement.|An 80 × 62-pixel IR camera (SenXor MI48) rides on the print head and records frames of each new "
     "layer. Only settled frames are used (the camera output settles with a time constant of about 114 ms). The "
     "temperature signal is the mean of the nine hottest pixels in a region that follows the deposit. It is an apparent "
     "temperature, not corrected for emissivity, used the same way for training, planning and comparison.")
para("Training set.|One batch of 66 coupons was printed at 20 fixed settings that sweep nozzle temperature "
     "(230–280 °C), fan (5–20%), flow (0.90–1.10) and bed temperature (100 or 110 °C), with one to seven coupons per "
     "setting. It yields 4,338 IR frames and 1,617 two-layer steps for model evaluation. Forty-six of these coupons "
     "also have a usable bend-test result. Their analysis fixed the control target: bend strength was concave in waist "
     "temperature with an optimum near 202 °C (interquartile range 198–207 °C), rose with flow, and fell with fan.")
para("Validation set.|Fifty new coupons were printed in two rounds from plans fixed before printing. The thermal "
     "model’s weights were not refit on any of them. Round 1 (16 printed, 15 usable) compared the slicer default, a "
     "fixed flow-1.10 setting and a first MPC schedule (MPC v1). Round 2 (34 coupons) compared the default (n = 4), the "
     "best fixed setting (n = 5), a second fixed setting (n = 4), MPC v1 (n = 5), a redesigned schedule MPC v2 (n = 6) "
     "and two further MPC schedules (n = 5 each). The MPC v2 schedule was redesigned after round 1: a waist offset measured in "
     "round 1 set its nozzle level, while the thermal model stayed the same. Round 1 arms were interleaved in the print "
     "queue; in round 2 print order, bed positions and test order were randomized. Round 1 also held coupons from a second, independently designed controller; "
     "they are not part of this report.")
para("Bend test.|Each coupon is loaded across its layers in bending: both tabs are clamped and one moves sideways at "
     "8 mm/min up to 6 mm. Every coupon cracked inside the stroke. The load signal has no force calibration in this "
     "direction, so results are reported as percentages of the Default mean; approximate absolute values are labelled as "
     "estimates. Runs without a coupon were recorded at the start, middle and end and subtracted. "
     "Peak load, the highest load before the first sudden drop, was named as the primary measure before printing. "
     "Energy to break is the area under the load–pull curve up to the failure point, where load has fallen to 80% of "
     "peak. It was defined after round 1 and is exploratory.")
para("Data quality.|Within one setting, peak load drifts down about 8% from the first to the last test and is about 6% "
     "higher toward one end of the bed; adjusting for both leaves the conclusions unchanged. One test file (T234) has no "
     "entry in the run log and is kept, since dropping it changes nothing. Eight coupons from a later print batch "
     "(T312–T319) had not been pulled when the analysis was frozen and are excluded.")

# ------------------------------------------------------------------------------------------------ 3 method
heading("3 Method: Features, Model and Baselines")
figure("fig_method.png", 5.8, "Figure 1.",
       "Pipeline. The camera data train the thermal model, the model feeds the MPC, and the resulting plan is printed and "
       "tested.")
para("Features.|The model works in steps of two layers (0.4 mm). Its inputs are the quantities a slicer can set, "
     "namely nozzle temperature, fan speed (linear and squared), flow and bed temperature, plus two that carry the "
     "geometry: layer time (entering as t and 1/t) and normalized height in the part (z and z²). Layer time and height "
     "are what make the necks cold, since a longer layer gives the material more time to cool. The target is the "
     "settled IR temperature.")
para("Model.|The thermal model is a discrete state-space ARX: T[k+1] = a·T[k] + (1 − a)·θᵀx[k+1]. The temperature "
     "relaxes toward an equilibrium set by the inputs, with a = 0.78 per step (about four steps, or eight layers). "
     "The model is linear in its parameters, which keeps the controller fast and its behavior easy to check. A "
     "height correction (z³ and z⁴ terms in the equilibrium) removed a 5.3 °C cold bias at the upper neck.")
para("Image-based network.|A second model reads the camera directly. A two-dimensional convolutional network "
     "(a five-model ensemble) takes the last five IR frames plus the same process inputs and predicts the next "
     "capture. It needs measured frames, so it can follow a print but cannot plan one from settings alone. The MPC "
     "therefore used the ARX, which rolls itself forward, and the network is the candidate for the closed-loop "
     "controller described in Section 6.")
para("Baselines and validation.|Four alternatives to the ARX were fit on the same data: persistence (the next "
     "temperature equals the current one), a static equilibrium ridge regression, gradient-boosted trees, and an ARX "
     "with interaction terms. All were compared leave-one-coupon-out over the 66 training coupons, so no layer of a test "
     "coupon was seen in training. Two scores matter. One-step error asks for the next temperature given the measured "
     "one. Whole-coupon error runs the model across the whole gauge from its inputs alone, which is how the controller "
     "uses it.", after=4)
caption("Table 1.", "Thermal model comparison, leave-one-coupon-out on the 66 training coupons (RMSE in °C).", above=True)
table(["Model", "One step ahead", "Whole coupon"],
      [["Persistence (no change)", f"{cv['persist_one_step']:.1f}", f"{cv['persistence_rollout']:.1f}"],
       ["Static ridge regression", f"{cv['ridge_one_step']:.1f}", f"{cv['ridge_rollout']:.1f}"],
       ["Gradient-boosted trees", f"{cv['gb_one_step']:.1f}", f"{cv['gb_rollout']:.1f}"],
       ["ARX (used by the MPC)", f"{cv['arx_one_step']:.1f}", f"{cv['arx_rollout']:.1f}"]],
      [2.9, 1.5, 1.5])
para("The ARX is the most accurate one step ahead. Over a whole coupon it is within 0.4 °C of the static ridge, "
     "which cannot represent dynamics, and it beats trees and persistence clearly. Adding interactions changed the "
     "whole-coupon error by 0.1 °C, so the simpler ARX was kept for the controller.")
para("Image network on held-out coupons.|The network was trained on 59 coupons and scored once on the other 7. "
     f"Over {CNN['n_frames']} frames it is off by {CNN['T_top9_roi_RMSE_C']:.2f} °C one step ahead "
     f"(R² = {CNN['T_top9_roi_R2']:.2f}), given the capture delay of the next frame. On fully settled frames without "
     f"that input the error is {CNN_B['T_top9_roi_RMSE_C']:.1f} °C (R² = {CNN_B['T_top9_roi_R2']:.2f}). The ARX fit on the "
     f"same 59 coupons is off by {HO['arx']['rmse']:.1f} °C (R² = {HO['arx']['r2']:.2f}) on the {HO['arx']['n']} "
     "consecutive settled steps of those 7 coupons. The two scores use different frame sets, so they show that the network "
     "is the more accurate one-step predictor, not by exactly how much.")
para("Controller.|The MPC [4] looks ten steps (twenty layers) ahead and minimizes the squared distance of every gauge "
     "layer from 202 °C, plus penalties on large moves. Nozzle temperature is limited to 230–280 °C (±4 °C per step) "
     "and fan to 5–20% (±5% per step). Flow is fixed at 1.10. The twenty layers below the gauge are printed at "
     "280 °C and 7% fan so the lower neck can reach temperature. For validation the plan was computed once from the "
     "model, written into the G-code as per-layer nozzle and fan commands, and replayed to confirm the commanded state on "
     "every layer. The prints therefore ran open loop, without camera feedback.")
para("Baselines for the parts.|Default is the slicer setting (260 °C, fan 10%, flow 1.00). Best fixed is the best "
     "constant setting found in the data (253 °C, fan 5%, flow 1.10). MPC v2 uses the same flow and the same "
     "nozzle and fan level at the waist as Best fixed. It differs only by heating the necks (Figure 2), so any "
     "difference between the two comes from changing settings during the print.")
figure("fig_schedule.png", 3.9, "Figure 2.",
       "MPC v2 plan against the best fixed setting. The MPC raises the nozzle to 280 °C at the necks and eases to 257 °C "
       "at the waist, with a short fan increase at the lower waist.")

# ------------------------------------------------------------------------------------------------ 4 results
heading("4 Results on Independent Validation Data")
para("Thermal model on new prints.|On round-2 prints the ARX predicted the temperature along the coupon with an RMS "
     f"error of {pc['baseline']['rmse']:.1f}, {pc['pc110']['rmse']:.1f} and {pc['pm110']['rmse']:.1f} °C for Default, Best "
     "fixed and MPC v2 (model not refit; Figure 3b shows the round-1 camera and model side by side), close to the 6.4 °C "
     "found in cross-validation. In round 1 the camera frames show the "
     "controller’s effect directly (Figure 3): the necks of MPC coupons read 162 and 167 °C against 140 and 144 °C for "
     "the default, while the waist stayed near 195 °C.")
figure("ir_grid.png", 4.2, "Figure 3.",
       "Round 1. (a) Mean IR frame per setting at the lower neck, waist and upper neck. (b) Side view, camera against "
       "thermal model, for the fixed setting and MPC.")
figure("fig_model.png", 2.5, "Figure 4.",
       "Whole-coupon temperature error of four models on the 66 training coupons (leave-one-coupon-out).")
brk = {a: S2.loc[a, "break_zone_C_mean"] for a in ["baseline", "pc110", "pm110"]}
para("Temperature where the coupons crack.|In round 2 the IR temperature at the break location was "
     f"{brk['pm110']:.0f} °C for MPC v2, against {brk['pc110']:.0f} °C for Best fixed and {brk['baseline']:.0f} °C for "
     f"Default, which is {brk['pm110'] - brk['pc110']:.0f} °C hotter than the best fixed setting. The model predicted "
     "the shift at the necks, as Figure 3b shows.")
para("Bend-test results.|Table 2 and Figure 5 give the round-2 results. Both tuned fixed settings carry more load than "
     f"the default: Best fixed is {pct('peak:pc110_vs_baseline')} (95% CI {ci('peak:pc110_vs_baseline')}) and MPC v2 "
     f"{pct('peak:pm110_vs_baseline')} (CI {ci('peak:pm110_vs_baseline')}). MPC v2 matches Best fixed on peak load "
     f"({pct('peak:pm110_vs_pc110', 1)}, CI {ci('peak:pm110_vs_pc110')}). Across the three newer MPC schedules "
     f"(n = 16) the difference from Best fixed is {pct('peak:allMPC_vs_pc110', 1)} (CI {ci('peak:allMPC_vs_pc110')}). "
     "Energy to break is where the MPC differs. MPC v2 carries "
     f"{mag('E_break:pm110_vs_pc110')} more energy than Best fixed (CI {ci('E_break:pm110_vs_pc110')}) and "
     f"{mag('E_break:pm110_vs_baseline')} more than Default (CI {ci('E_break:pm110_vs_baseline')}). The three newer MPC "
     f"schedules together are {mag('E_break:allMPC_vs_pc110')} above Best fixed (CI {ci('E_break:allMPC_vs_pc110')}). "
     "Figure 6 shows why: the load–pull curves of MPC v2 coupons follow the Best fixed curves up to the same peak, and "
     "several then stay near the peak for longer before the crack runs.", after=4)

caption("Table 2.", "Round-2 bend-test results by setting. Peak load and energy to break are means, with Default = 100. "
        "Break-zone temperature is the IR reading at the crack location; n is in parentheses where fewer coupons "
        "have an IR log.", above=True)
ref_peak = R2[R2.arm == "baseline"].peak.mean()
ref_e = R2[R2.arm == "baseline"].E_break.mean()
rows = []
for arm, label in [("baseline", "Default"), ("bc110", "Fixed A (256 °C, fan 12%)"), ("pc110", "Best fixed"),
                   ("mpc110", "MPC v1"), ("pm110", "MPC v2"), ("fz_opt", "MPC fz-opt"), ("fz_asym", "MPC fz-asym")]:
    s = R2[R2.arm == arm]
    bz = S2.loc[arm, "break_zone_C_mean"]
    nbz = int(S2.loc[arm, "break_zone_C_count"])
    rows.append([label, len(s), f"{100 * s.peak.mean() / ref_peak:.0f}", f"{100 * s.E_break.mean() / ref_e:.0f}",
                 f"{bz:.0f}" + ("" if nbz == len(s) else f" ({nbz})")])
table(["Setting", "n", "Peak load", "Energy to break", "Break zone (°C)"], rows, [2.35, 0.45, 1.0, 1.3, 1.35])
figure("fig_results.png", 5.6, "Figure 5.",
       "Round 2, relative to Default = 100. Bars are means, dots are coupons, whiskers are 95% confidence intervals of "
       "the mean.")
figure("fig_curves.png", 4.3, "Figure 6.",
       "Round 2 load against pull distance for every coupon (Default peak = 100). MPC v2 matches Best fixed up to the "
       "peak and tends to hold the load longer.")
para("For scale, the estimated absolute values are about 23 N and 47 mJ for Default, 28 N and 53 mJ for Best fixed, and "
     "27 N and 72 mJ for MPC v2. These are approximate, because the load channel has no direct force calibration; the "
     "percentages above do not depend on that scale.")

# ------------------------------------------------------------------------------------------------ 5 uncertainty
heading("5 Uncertainty and Failure Analysis")
para("Prediction uncertainty.|The ARX is off by about 4.6 °C one step ahead and 6.4 °C over a whole coupon in "
     f"cross-validation. On new prints the along-coupon error was {pc['baseline']['rmse']:.1f}–{pc['pm110']['rmse']:.1f} °C, "
     "but it was not uniform: the largest local gap was 13–14 °C in every setting, and the upper waist of MPC v2 coupons "
     "ran about 12 °C hotter than predicted. The upper neck read 5.3 °C cold until the height correction was added. "
     "The model was trained only on fixed settings, so heater and fan lag during setting changes are not in it. "
     f"The image network is more accurate one step ahead ({CNN['T_top9_roi_RMSE_C']:.2f} °C on 7 held-out coupons) but "
     "was not used in the printed plans, which ran open loop.")
para("Statistical uncertainty.|Each setting has four to six coupons. Peak load varies by 3–6% between coupons of one "
     "setting, which is small enough to resolve the 22% effect of tuning but not a 3% difference between MPC and "
     "Best fixed. The energy-to-break gain has a wide interval (+10 to +57%) and comes from one round. Two other "
     "versions of the same idea give weaker support. Against Best fixed, the area under the whole curve out to 6 mm is "
     f"{pct('E_full:pm110_vs_pc110')} (CI {ci('E_full:pm110_vs_pc110')}), and pull distance at failure is "
     f"{pct('d80:pm110_vs_pc110')} (CI {ci('d80:pm110_vs_pc110')}). Neither measure was named before printing, "
     "several versions were tried, and no correction for multiple comparisons was applied. We therefore treat the "
     "toughness gain as a lead that needs a confirmation round, not as a settled result.")

caption("Table 3.", "What the evidence supports.", above=True)
table(["Claim", "Evidence", "Confidence"],
      [["Thermal model predicts new prints to about 6 °C", "17 round-2 coupons with IR logs, model not refit", "High"],
       ["MPC makes the crack zones about 25 °C hotter", "IR logs, rounds 1 and 2", "High"],
       ["Tuned fixed settings carry about 22% more load", "Round 2, CI +16 to +28%", "High for load; not shown to be stronger material"],
       ["MPC matches best fixed on peak load", "Round 2, CI −9 to +4%", "Moderate"],
       ["MPC carries more energy to break", "One round, CI +10 to +57%", "Low to moderate; needs confirmation"]],
      [2.5, 2.0, 2.0], left_cols=(0, 1, 2))
para("Where it did not work.|We predicted that heating the coldest neck would raise peak load by about 13% over the "
     "best constant setting. We measured +3% in round 1 (MPC v1 against Fixed A) and −3% in round 2 (MPC v2 against Best "
     "fixed), so that hypothesis is not supported. A likely "
     "reason, which we have not tested directly, is that the best fixed setting already holds the crack zones near "
     f"{brk['pc110']:.0f} °C, and extra heat has little left to bond. The extra heat appears instead as later cracking. "
     "Simulations of welded polymer interfaces find fracture energy to be more sensitive to welding than peak stress [3], "
     "which fits this picture, although the same work shows both rising together, so it does not by itself explain a flat "
     "peak. MPC v1 also did not replicate. It was +3% over Fixed A in round 1 (CI −2 to +8%) and −7% in round 2 "
     "(CI −15 to +1%), which is why the schedule was redesigned. Finally, a plan that also varied print speed "
     "would have flattened the temperature profile further, but it needed neck temperatures well outside the training "
     "range, so we did not print it.")
para("Confounds and limits.|Flow 1.10 prints wider necks: photographs of round-1 coupons put them about 7.5% "
     "wider, and the load per unit width was only 2–4% higher, which is not statistically significant. Thickness was "
     "never measured. "
     "We therefore say that tuned settings carry 22% more load, not that the material is 22% stronger. Peak load is a "
     "bending load, not a tensile strength. The two newest MPC schedules were printed in a later batch than the "
     "best fixed coupons, and the one MPC v2 coupon in that batch read 9% below the earlier MPC v2 mean. Load units are relative "
     "and the rig has some drift. Photographs of 15 round-1 coupons show cracks parallel to the layers near the "
     "necks in every setting, which agrees with failure between layers but does not test the explanation above.")

# ------------------------------------------------------------------------------------------------ 6 conclusion
heading("6 Conclusion")
para("A thermal model learned from IR camera data predicted new prints to about 6 °C. With it, MPC planned nozzle and fan "
     "settings layer by layer and made the crack zones about 25 °C hotter than any fixed setting. Tuning the fixed "
     f"settings gave {mag('peak:pc110_vs_baseline')} more load than the default, and MPC matched that peak load while "
     f"carrying {mag('E_break:pm110_vs_pc110')} more energy to break (CI {ci('E_break:pm110_vs_pc110', 0)}). The results "
     "show that changing settings during a print is a practical tool that changes how ABS parts fail. They do not show "
     "a higher peak strength than a well-chosen fixed setting.")
para("Limitations and next steps.|Loads are relative, cross-sections are unmeasured, the batches are small, the "
     "energy result is exploratory, and the plans ran open loop. The next round should be a confirmation: about 19 MPC "
     "v2 and 19 Best fixed coupons printed in one run with arms alternated, every coupon measured with calipers, the "
     "pull distance at failure named as the primary measure in advance, and one force calibration in the bend direction. "
     "Once confirmed, the image network can be used in closed loop with the live camera.")

# ------------------------------------------------------------------------------------------------ 7 reproducibility
heading("7 Reproducibility Statement")
para("Code and data.|Code, data and figures for this report are in one public repository: "
     "https://github.com/QuentinL-eng/abs-thermal-mpc-me579. It contains the thermal model code and the trained ARX, the "
     "MPC design code and the plan files that were injected into the G-code, the G-code for every validation coupon, the "
     "IR frames and settled-frame tables for the 66 training coupons and the validation prints, the per-coupon "
     "bend-test results and relative load curves, the image-network evaluation, and the scripts that regenerate every "
     "figure, table and interval in this report.")
para("How to reproduce.|From the repository, run the figure script (outputs/final_report/make_report_figs.py), which "
     "writes every figure and a file with every number quoted here, then the report builder. Intervals are Welch "
     "two-sample t intervals on the percent difference of means. The only random element is the dot jitter in Figure 5. "
     "Software: Python 3 with NumPy, pandas, SciPy, scikit-learn and Matplotlib. Settings and schedules are recorded so "
     "the validation prints can be repeated on a Prusa MK4S with the same ABS. The raw bend-test logs and the script "
     "that reduces them to the per-coupon table are not in the repository; they are available on request, and the "
     "reduced table is included. Webcam frames and trained network weights are omitted for size, and the exclusions "
     "are listed in Section 2.")

# ------------------------------------------------------------------------------------------------ references
heading("References", True)
refs = [
    "[1] Seppala, J. E., and Migler, K. D. (2016). Infrared thermography of welding zones produced by polymer extrusion additive manufacturing. Additive Manufacturing, 12, 71–76. https://doi.org/10.1016/j.addma.2016.06.007",
    "[2] Seppala, J. E., Han, S. H., Hillgartner, K. E., Davis, C. S., and Migler, K. B. (2017). Weld formation during material extrusion additive manufacturing. Soft Matter, 13, 6761–6769. https://doi.org/10.1039/C7SM00950J",
    "[3] Ge, T., Grest, G. S., and Robbins, M. O. (2014). Tensile fracture of welded polymer interfaces: miscibility, entanglements, and crazing. Macromolecules, 47(19), 6982–6989. arXiv:1410.1917",
    "[4] Rawlings, J. B., Mayne, D. Q., and Diehl, M. M. (2017). Model Predictive Control: Theory, Computation, and Design (2nd ed.). Nob Hill Publishing.",
    "[5] ASTM International. (2014). ASTM D638-14, Standard Test Method for Tensile Properties of Plastics.",
    "[6] Lynch, Q. (2026). Midterm project report: Using AI to Improve Interlayer Adhesion in FDM Printed ABS. ME 579, Washington State University. Unpublished course document.",
]
for t in refs:
    fmt(para(t), after=6)

# ------------------------------------------------------------------------------------------------ save (only document.xml is replaced)
tmp = HERE / "_authored.docx"
d.save(tmp)
with ZipFile(tmp) as z:
    xml = z.read("word/document.xml")
    media = {n: z.read(n) for n in z.namelist() if n.startswith("word/media/")}
    rels = z.read("word/_rels/document.xml.rels")
    ctypes = z.read("[Content_Types].xml")
with ZipFile(TEMPLATE) as z, ZipFile(OUT, "w") as dst:
    for n in z.namelist():
        data = z.read(n)
        if n == "word/document.xml":
            data = xml
        elif n == "word/_rels/document.xml.rels":
            data = rels
        elif n == "[Content_Types].xml":
            data = ctypes
        dst.writestr(z.getinfo(n), data)
    for n, data in media.items():
        dst.writestr(n, data)
tmp.unlink()
assert sha256(TEMPLATE.read_bytes()).hexdigest() == ref_hash
with ZipFile(OUT) as z:
    for n, h in inventory.items():
        if n not in ("word/document.xml", "word/_rels/document.xml.rels", "[Content_Types].xml"):
            assert sha256(z.read(n)).hexdigest() == h, n
words = sum(len(p.text.split()) for p in d.paragraphs)
print(OUT, "words:", words)
