#!/usr/bin/env python3
"""Fill the ME579 poster template (48 x 36 in) with the project content.

    <venv>/bin/python build_poster.py [template.pptx]

Template shapes, positions, sizes, the logo and the dotted column guides are left as they are. Each red section
rectangle keeps its place and gets a heading; a white card inside it holds the text and figures.
Needs python-pptx. Figures come from make_report_figs.py / make_poster_figs.py / make_poster_irgrid.py.
Three colours only: crimson (MPC and emphasis), blue (Best fixed), gray (Default), plus black/white text.
"""
import copy
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
PHOTOS = HERE.parent / "final_presentation" / "figs"
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/Poster template.pptx"
OUT = HERE / "ME579_Poster.pptx"
N = json.loads((FIGS / "numbers.json").read_text())

INK = RGBColor(0x1A, 0x1A, 0x1A)
CRIMSON = RGBColor(0x98, 0x1E, 0x32)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAYC = RGBColor(0x8C, 0x8C, 0x8C)
RED_TEMPLATE = RGBColor(0xC0, 0x00, 0x00)
FONT = "Arial"
BODY = 28          # pt, template asks for 24 or larger
HEAD = 54          # pt, template asks for 36 or larger

prs = Presentation(TEMPLATE)
slide = prs.slides[0]
by_name = {}
for sh in slide.shapes:
    by_name.setdefault(sh.name, []).append(sh)


def style_run(r, size, bold=False, color=INK, italic=False):
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", FONT)


def set_title():
    title = [s for s in slide.shapes if s.is_placeholder and s.placeholder_format.type is not None
             and "TITLE" in str(s.placeholder_format.type)][0]
    runs = title.text_frame.paragraphs[0].runs
    assert len(runs) == 4, len(runs)
    runs[0].text = "Mid-Print Thermal Control of ABS"
    runs[0].font.bold = True
    runs[1].text = "ME579: AI in Manufacturing"
    runs[2].text = "Quentin Lynch (Group [#]), Satyajit Mojumder (Mentor)"
    runs[2].font.bold = True
    runs[3].text = "Student, School of Mechanical and Materials Engineering, WSU, Pullman"
    for r in runs:
        r.font.name = FONT


def panel(name, heading):
    """Re-head a red rectangle and put a white card inside it. Returns the card's (x, y, w, h) in EMU."""
    rect = by_name[name][0]
    tf = rect.text_frame
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    p = tf.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for el in p._p.findall(qn("a:endParaRPr")):
        p._p.remove(el)
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = heading
    style_run(r, HEAD, True, WHITE)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.35)
    tf.margin_top = Inches(0.22)
    tf.word_wrap = True
    inset = Inches(0.3)
    top = Inches(1.45)
    x, y, w, h = rect.left + inset, rect.top + top, rect.width - 2 * inset, rect.height - top - inset
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.fill.background()
    card.shadow.inherit = False
    card.name = f"Card: {heading}"
    return x, y, w, h


class Flow:
    """Stack content top-down inside a card, in inches."""

    def __init__(self, card, pad=0.25):
        self.x, self.y, self.w, self.h = card
        self.pad = Inches(pad)
        self.cursor = self.y + self.pad
        self.bottom = self.y + self.h

    @property
    def inner_w(self):
        return self.w - 2 * self.pad

    def gap(self, inches):
        self.cursor += Inches(inches)

    def text(self, paras, height, size=BODY, align=PP_ALIGN.LEFT, bullets=False, space_after=8, anchor=MSO_ANCHOR.TOP):
        """paras: list of paragraphs; each is a string or a list of (text, bold, crimson) runs."""
        tb = slide.shapes.add_textbox(self.x + self.pad, self.cursor, self.inner_w, Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.02)
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space_after)
            p.line_spacing = 1.0
            if isinstance(para, str):
                para = [(para, False, False)]
            for t, b, c in para:
                r = p.add_run()
                r.text = t
                style_run(r, size, b, CRIMSON if c else INK)
            if bullets:
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", str(int(Inches(0.45))))
                pPr.set("indent", str(-int(Inches(0.45))))
                bu = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
                pPr.append(bu)
                ch = pPr.makeelement(qn("a:buChar"), {"char": "•"})
                pPr.append(ch)
        self.cursor += Inches(height)
        return tb

    def picture(self, path, width_in=None, height_in=None, center=True):
        im = Image.open(path)
        ar = im.size[1] / im.size[0]
        if width_in is None:
            width_in = height_in / ar
        w = Inches(width_in)
        h = Inches(width_in * ar)
        left = self.x + (self.w - w) // 2 if center else self.x + self.pad
        pic = slide.shapes.add_picture(str(path), left, self.cursor, width=w, height=h)
        self.cursor += h
        return pic

    def check(self, label):
        over = (self.cursor - self.bottom) / 914400
        print(f"{label:34s} used to {(self.cursor - self.y) / 914400:5.2f} of {self.h / 914400:5.2f} in"
              + ("   <-- OVERFLOW" if over > 0 else ""))


B = lambda t: (t, True, False)  # noqa: E731
C = lambda t: (t, True, True)   # noqa: E731
T = lambda t: (t, False, False)  # noqa: E731

set_title()

# ------------------------------------------------------------------------------------------------ Introduction
f = Flow(panel("Rectangle 2", "Introduction"))
f.text([[T("Layers weld only while the interface is hot, so "), B("layer bonding limits parts loaded across layers.")],
        [T("With fixed settings the necks print "), C("55–60 °C colder"), T(" than the waist, and bars crack there.")],
        [T("Idea: "), B("IR temperature feedback + model predictive control (MPC)"), T(" changing nozzle and fan mid-print.")]],
       3.75, size=32, bullets=True, space_after=7)
f.picture(PHOTOS / "coupon_cracks.jpg", width_in=10.2)
f.text(["A bar after the bend test: the crack runs along the layers at the neck."], 0.5, size=25, align=PP_ALIGN.CENTER)
f.check("Introduction")

# ------------------------------------------------------------------------------------------------ Problem definition
f = Flow(panel("Rectangle 4", "Problem Definition"))
f.text([[C("Q1  "), T("Can a model learned from IR camera data predict the next layers’ temperature on prints it has "
                      "never seen? "), B("(regression)")],
        [C("Q2  "), T("Can an MPC that uses it make the crack zones hotter and the bars stronger than the default "
                      "and the best fixed setting? "), B("(bend-test load, energy)")]],
       3.9, size=34, space_after=12)
f.check("Problem definition")

# ------------------------------------------------------------------------------------------------ Data collection
f = Flow(panel("Rectangle 5", "Data Collection and analysis"))
f.text([[B("Training: "), T("66 ABS Type V coupons at 20 fixed settings (nozzle 230–280 °C, fan 5–20 %, flow 0.90–1.10). "
                             "IR camera on the print head: 4,338 frames.")],
        [B("Validation: "), T("50 new coupons in two rounds, printed from plans fixed in advance.")],
        [B("Bend test "), T("to failure: peak load and energy to break, shown relative to Default = 100.")]],
       4.1, size=32, bullets=True, space_after=7)
y0 = f.cursor
pic = f.picture(PHOTOS / "printer.jpg", width_in=5.6, center=False)
pic.left = f.x + f.pad
photo_h = pic.height
cap_y = pic.top + pic.height
# caption under the photo
tb = slide.shapes.add_textbox(pic.left, cap_y + Inches(0.05), pic.width, Inches(0.9))
tb.text_frame.word_wrap = True
r = tb.text_frame.paragraphs[0].add_run()
r.text = "IR camera on the print head"
style_run(r, 24, False, INK)
tb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
# settings table to the right of the photo
rows = [["Setting", "Nozzle", "Fan", "Flow", "n"],
        ["Default", "260 °C", "10 %", "1.00", "4"],
        ["Best fixed", "253 °C", "5 %", "1.10", "5"],
        ["MPC v2", "257–280 °C", "5–14 %", "1.10", "6"]]
col_w = [2.05, 2.45, 1.6, 1.25, 0.65]
tbl_left = pic.left + pic.width + Inches(0.35)
shape = slide.shapes.add_table(4, 5, tbl_left, y0 + Inches(0.2), Inches(sum(col_w)), Inches(3.0))
tbl = shape.table
tblPr = tbl._tbl.tblPr
for attr in ("firstRow", "bandRow"):
    tblPr.set(attr, "0")
sid = tblPr.find(qn("a:tableStyleId"))
if sid is not None:
    tblPr.remove(sid)
for j, w in enumerate(col_w):
    tbl.columns[j].width = Inches(w)
fills = {1: GRAYC, 2: RGBColor(0x2F, 0x78, 0xB7), 3: CRIMSON}
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(0.78)
    for j, t in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = ""
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.fill.solid()
        if i == 0:
            cell.fill.fore_color.rgb = INK
            style_run(r, 27, True, WHITE)
        else:
            cell.fill.fore_color.rgb = fills[i]
            style_run(r, 27, True, WHITE)
f.cursor = cap_y + Inches(0.8)
f.text([[T("Both tuned settings use flow 1.10. MPC v2 shares Best fixed’s waist setting and only "), B("heats the necks.")]],
       1.3, size=28, space_after=0)
f.check("Data collection")

# ------------------------------------------------------------------------------------------------ Methods
f = Flow(panel("Rectangle 6", "Methods"))
f.picture(FIGS / "poster_method.png", width_in=13.2)
f.gap(0.1)
f.text([[B("Features: "), T("nozzle, fan, flow, bed, layer time, height in the part.")],
        [B("Model: "), T("linear ARX, T[k+1] = a·T[k] + (1−a)·θᵀx, plans the MPC. Image network (2D CNN) predicts the next camera frame. "
                         "Baselines: no-change, ridge, boosted trees.")],
        [B("MPC: "), T("looks 10 steps ahead, holds every layer near "), B("202 °C"), T(". Nozzle 230–280 °C, fan 5–20 %.")]],
       4.1, size=31, bullets=True, space_after=7)
f.check("Methods")

# ------------------------------------------------------------------------------------------------ Results (col 2)
f = Flow(panel("Rectangle 9", "Results"))
f.text([[C("Model beats every baseline")]], 0.62, size=30, space_after=0)
f.picture(FIGS / "poster_model.png", width_in=6.6)
f.text([[C("One step: ARX 4.6 °C; image net 2.78 °C (R² 0.99)")]], 0.62, size=30, space_after=0)
f.gap(0.1)
f.text([[C("MPC makes the necks ≈ 22 °C hotter")]], 0.62, size=30, space_after=0)
f.picture(FIGS / "ir_grid_poster.png", width_in=8.7)
f.gap(0.1)
f.text([[C("Uncertainty and failure analysis")]], 0.7, size=36, space_after=0)
f.text([[B("Prediction: "), T("ARX 4.6 °C per step, ≈ 6 °C along new prints. Image net 2.78 °C on 7 held-out bars, not used in the prints. Heater and fan lag not modeled.")],
        [B("Peak load missed: "), T("heating the necks did not raise it. Predicted +13 %, measured +3 % and −3 %.")],
        [B("Energy gain is exploratory: "), T("one round, 4–6 bars per setting, CI +10 to +57 %.")],
        [B("Bar size unmeasured: "), T("flow 1.10 prints necks ≈ 7.5 % wider. Say “carries more load,” not “stronger material.”")]],
       4.4, size=27, bullets=True, space_after=7)
f.check("Results")

# ------------------------------------------------------------------------------------------------ Results cont'd (col 3)
f = Flow(panel("Rectangle 10", "Results Cont’d"))
f.text([[C("Bend test, round 2: "), T("tuned settings carry "), C("22 % more load"), T("; MPC matches that peak and "
                                                                                    "carries "), C("33 % more energy"), T(" than Best fixed")]],
       1.25, size=30, space_after=0)
f.picture(FIGS / "poster_results.png", width_in=11.6)
f.gap(0.1)
f.picture(FIGS / "poster_curves.png", width_in=8.9)
f.text([[T("Every bar, round 2: MPC v2 often holds the load longer.")]], 0.55, size=25, align=PP_ALIGN.CENTER, space_after=0)
f.check("Results cont'd")

# ------------------------------------------------------------------------------------------------ Conclusion
f = Flow(panel("Rectangle 11", "Conclusion and Future work"))
f.text([[C("Changing settings mid-print changes how ABS parts fail.")]], 1.2, size=33, space_after=0)
f.text([[T("Model: "), B("6.4 °C"), T(" error over a whole new coupon.")],
        [T("MPC made the crack zones "), B("≈ 25 °C hotter"), T(" than any fixed setting.")],
        [T("Peak load: tuning gave "), B("+22 %"), T(" over Default; MPC matched it (−3 %, CI −9 to +4 %).")],
        [T("Energy to break: MPC "), B("+33 %"), T(" over Best fixed (CI +10 to +57 %, exploratory).")],
        [B("Next: "), T("19 vs. 19 confirmation round, measure cross-sections, calibrate load, close the loop.")]],
       5.7, size=33, bullets=True, space_after=8)
f.check("Conclusion")

# ------------------------------------------------------------------------------------------------ References / Acknowledgements
refs = [sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip() == "References"][0]
tf = refs.text_frame
tf.word_wrap = True
tf.vertical_anchor = MSO_ANCHOR.TOP
for p in list(tf.paragraphs)[1:]:
    p._p.getparent().remove(p._p)
p0 = tf.paragraphs[0]
for r in list(p0.runs):
    r._r.getparent().remove(r._r)
p0.alignment = PP_ALIGN.LEFT
r = p0.add_run()
r.text = "References"
style_run(r, 36, True, INK)
_pp = p0._p.get_or_add_pPr()
_pp.set("marL", "0")
_pp.set("indent", "0")
_pp.append(_pp.makeelement(qn("a:buNone"), {}))
for t in ["Seppala & Migler, Addit. Manuf. 12 (2016) 71–76",
          "Seppala et al., Soft Matter 13 (2017) 6761–6769",
          "Ge, Grest & Robbins, Macromolecules 47 (2014) 6982",
          "Rawlings, Mayne & Diehl, Model Predictive Control (2017)"]:
    p = tf.add_paragraph()
    p.alignment = PP_ALIGN.LEFT
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = t
    style_run(r, 27, False, INK)
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    pPr.append(pPr.makeelement(qn("a:buNone"), {}))

ack = [sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip() == "Acknowledgements"][0]
tf = ack.text_frame
tf.word_wrap = True
p0 = tf.paragraphs[0]
for r in list(p0.runs):
    r._r.getparent().remove(r._r)
p0.alignment = PP_ALIGN.LEFT
r = p0.add_run()
r.text = "Acknowledgements: "
style_run(r, 36, True, INK)
r = p0.add_run()
r.text = "Satyajit Mojumder (mentor), ME 579, WSU"
style_run(r, 30, False, INK)

prs.save(OUT)
print("wrote", OUT)
