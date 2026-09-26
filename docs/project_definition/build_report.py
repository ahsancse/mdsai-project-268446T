"""Build the Milestone 1 Project Definition report as DOCX and PDF (max 3 pages, fixed template).
The content is defined once (CONTENT) and rendered twice: python-docx for Word, reportlab for PDF.
Run:  ../Dataset/.venv/bin/python build_report.py
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).parent
DOCX, PDF = HERE / "Project_Definition_Report.docx", HERE / "Project_Definition_Report.pdf"
FIG = HERE / "supporting/figures/architecture.png"
BLUE_HEX, INK2_HEX, HEAD_FILL = "1c5cab", "52514e", "dbe7f7"

# ------------------------------------------------------------------ CONTENT (single source of truth)
B = lambda t: (t, True)      # bold run
N = lambda t: (t, False)     # normal run

FIGS = HERE / "supporting/figures"
CONTENT = [
    ("meta", "MSc in Data Science & AI  ·  CS5998 Capstone Project  ·  Milestone 1: Project Definition"),
    ("title", "Small Models, Big Trust: Honest Toy Recommendations From a Small AI Model"),
    ("meta", "Prepared by Ahsan Shamsudeen (268446T)  ·  26 September 2026  ·  Code: https://github.com/<username>/lamaa-toy-assistant"),
    ("rule",),
    ("infostrip", [("Student", "Ahsan Shamsudeen"), ("Project type", "Recommendation / information retrieval"), ("Data", "Text + structured product data"), ("Duration", "12 weeks · individual"), ("Business context", "Lamaa World, lamaaworld.lk")]),

    ("callout", [B("Summary. "), N("Lamaa World is a Sri Lankan online toy store owned by the author. Parents message the store to ask what to buy, and staff "
        "answer by hand. This project builds a system that reads a parent's request, finds matching toys, and explains each choice using only real "
        "product facts and customer reviews. A small AI model, trained for this one job, is used instead of a large cloud model. The system is compared "
        "with a plain keyword search and with a large-model version, to see which gives better, more honest answers at lower cost.")]),

    ("heading", "1", "Problem statement"),
    ("para", [N("Parents describe what they want in normal sentences, for example \"my son is 5 and loves cars, something he can learn from, under Rs 5,000\". "
        "Online stores understand only categories and a price slider, so most of the meaning is lost. Chat assistants built on large AI models keep the "
        "meaning, but nothing checks their answers, and they may claim an age or a feature that is not true for the toy. They also send every message to a "
        "paid service abroad, even for simple, repeated jobs.")]),
    ("figure", FIGS / "problem.png", 13.6, "Figure 1. The two problems as seen at Lamaa World: the store loses the meaning; a general chatbot keeps it but nobody checks the answer."),
    ("para", [B("Main question. "), N("Can a small AI model, trained for one narrow task, support useful and honest toy recommendations while using far fewer "
        "tokens than a large model?")]),
    ("numbers", [
        [N("Does the small model read a parent's request (age, interest, budget) as accurately as a large model?")],
        [N("Does the new pipeline find the right toys at least as well as keyword search and the large-model version?")],
        [N("Does writing only from real evidence reduce untrue claims?")],
        [N("How much smaller are the token use, waiting time and cost?")],
    ]),
    ("table", [["Scope item (Guide §3)", "Choice for this project"],
               ["Problem type", "Recommendation / information retrieval"],
               ["Data type", "Text (reviews, product descriptions) and structured product tables (price, age, category)"],
               ["Technique category", "Natural language processing, search, recommender systems, fine-tuning of one small model"],
               ["System context", "End-to-end pipeline with a comparative evaluation and a small demo"],
               ["Boundaries", "One small model · one pipeline · one public benchmark · one small Sri Lankan catalogue test"]],
     [4.2, 13.6], 9.3),

    ("heading", "2", "Data source(s)"),
    ("bullets", [
        [B("Main dataset. "), N("Amazon Reviews 2023, Toys & Games section, released for research by UC San Diego. It has about 16.3 million reviews and 890,000 products, with review text, ratings, dates, prices and recommended ages.")],
        [B("Prepared subset (already done). "), N("31,913 children's toys, each with its 15 to 20 most helpful reviews: 609,590 reviews from 260,023 buyers. About 42% of these toys fall into categories Lamaa World sells today. All filtering rules are saved in one settings file so the numbers can be reproduced.")],
        [B("Test questions. "), N("60 to 100 realistic parent requests, written and checked by hand, so the evaluation does not depend on machine-generated examples.")],
        [B("Sri Lankan test data. "), N("A small export of the Lamaa World catalogue with public product information only: title, category, description, price and age. No customer data is used.")],
        [B("Known limits. "), N("Most Amazon ratings are five stars, so negative comments are rare. A quarter of toys have no price. Differences between the two catalogues will be reported as limitations.")],
    ]),

    ("heading", "3", "Intended methods (linked to programme modules)"),
    ("figure", FIGS / "idea.png", 14.0, "Figure 2. The pipeline: one small model reads the request, normal search finds the toys, and the answer is written only from evidence."),
    ("table", [["Stage", "What is done", "Module"],
               ["1  Prepare data", "Clean the text, tidy the product fields, make training and test splits (done)", "Big Data, Advanced Databases, Data Science"],
               ["2  Baseline search", "Age and budget filters plus keyword search (BM25)", "Advanced Data Mining"],
               ["3  Better search", "Add meaning-based search using sentence embeddings, combined with the keyword results", "Advanced Machine Learning"],
               ["4  Read the request", "Fine-tune one small open model (0.5 to 3 billion parameters) to fill a short form: age, interest, budget, type, things to avoid. A rule-based reader is the fallback", "Advanced Machine Learning, Advanced AI"],
               ["5  Recommend", "Use the form to filter and rank the toys with a simple, visible score", "Advanced Data Mining"],
               ["6  Explain", "Write two or three sentences using only the selected product facts and review quotes. A plain template is the fallback", "Advanced Machine Learning, Responsible AI"],
               ["7  Evaluate", "Compare the three systems with confidence intervals and significance tests", "Statistical Inference, Information Visualisation, Business Intelligence"]],
     [3.0, 10.4, 4.4], 9.3),
    ("table", [["System compared", "What it does"],
               ["A  Keyword baseline", "Age and budget filters plus keyword search. No AI model. This is what a store has today"],
               ["B  Large-model version", "A large cloud model reads the request and recommends from the same evidence. Used as a comparison and as a judge"],
               ["C  Proposed pipeline", "Small model reads the request → keyword and meaning-based search → answer written only from evidence"]],
     [4.2, 13.6], 9.3),
    ("table", [["What is measured", "How"],
               ["Reading the request", "Accuracy of the filled form: age, interest, budget"],
               ["Finding the toys", "Recall@10 and NDCG@10 on the test requests"],
               ["Honesty", "Share of claims in the answer that the evidence does not support"],
               ["Efficiency", "Tokens, seconds and cost per answer"],
               ["Human check", "Relevance and honesty rated on the hand-written parent requests"]],
     [4.2, 13.6], 9.3),

    ("heading", "4", "Expected outputs"),
    ("numbers", [
        [N("A cleaned, documented children's toy benchmark built from the public Amazon data, with reproducible preparation and splits.")],
        [N("A working baseline that uses filters and keyword search only.")],
        [N("A fine-tuned small model that turns a parent's request into a structured preference form.")],
        [N("A search component that combines keyword and meaning-based matching with simple product rules.")],
        [N("A prototype that recommends toys and explains each one from catalogue and review evidence.")],
        [N("A controlled comparison of the keyword baseline, the large-model version and the small-model pipeline.")],
        [N("Results tables covering recommendation quality, form accuracy, unsupported claims, tokens and time or cost.")],
        [N("A small test on the Lamaa World catalogue, to see whether the method works on a different catalogue without retraining.")],
        [N("A public code repository with setup steps, dependencies, settings, fixed random seeds and scripts that produce every result.")],
    ]),
    ("table", [["Week", "Required by the guide", "What will be shown"],
               ["4", "Scope, data, methods, outputs, risks", "This document; public repository in use from the start"],
               ["8", "Preprocessing, exploration, baseline and improved method, architecture, code, demo", "Working small model and search pipeline with first results, and a six-minute video"],
               ["12", "Final report, code link, reproducibility checklist", "Full experiments, error analysis, limitations, and everything needed to re-run the work"]],
     [1.4, 7.6, 8.8], 9.3),

    ("heading", "5", "Key risks and assumptions"),
    ("table", [["Feasibility check", "Assessment", "Verdict"],
               ["Data", "Downloaded, filtered and documented already", "Done"],
               ["Compute and money", "A 0.5 to 1.5 billion parameter model fine-tunes on the author's laptop; a 3 billion model needs a few rented GPU hours. Expected spend about USD 40 against a hard cap of USD 100", "Feasible"],
               ["Time", "One person, 12 weeks; the basic pipeline is built first and the scope is frozen once it works", "Feasible"],
               ["Evaluation", "60 to 100 hand-written requests; human checking kept small", "Feasible"]],
     [3.4, 11.8, 2.6], 9.3),
    ("table", [["Risk or assumption", "Level", "What will be done"],
               ["The small model is hard to train or not good enough", "Medium", "Use one small model with LoRA; if training fails, test the same model with a few written examples instead"],
               ["Limited computing power", "Medium", "Use the prepared subset and a compact model on a laptop or Google Colab; no large-scale training"],
               ["Training examples are machine-made", "Medium", "Check them by hand and test on the separate hand-written requests"],
               ["Untrue claims in answers", "Medium", "Answers may only use retrieved evidence; the rate of unsupported claims is measured"],
               ["Amazon toys differ from Sri Lankan toys", "Medium", "Treat the local catalogue as a small test, not a second project"],
               ["Scope growth", "High", "Freeze the scope once the core pipeline works; optional features never become requirements"]],
     [5.0, 1.6, 11.2], 9.3),
    ("para", [B("Left for future work: "), N("routing between several models, extra trained models for checking or writing, advanced ranking models, WhatsApp or "
        "Odoo integration, Sinhala and Tamil, live customer testing.")]),
    ("para", [B("Completion rule. "), N("The project is complete when the basic pipeline, the three-way comparison, the error analysis and the reproducible code are "
        "delivered. The Sri Lankan test is included only if it causes no delay. The only paid external service is the large model used for comparison and judging; "
        "its cost is recorded on every run.")]),
]

# ------------------------------------------------------------------ DOCX renderer
def render_docx():
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    BLUE, INK2 = RGBColor.from_string(BLUE_HEX), RGBColor.from_string(INK2_HEX)
    doc = Document()
    for s in doc.sections:
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.top_margin = s.bottom_margin = Cm(1.4); s.left_margin = s.right_margin = Cm(1.6)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(2); st.paragraph_format.space_before = Pt(0); st.paragraph_format.line_spacing = 1.0

    def shade(cell, hex_fill):
        tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill); tcPr.append(shd)

    def set_borders(table, color="c9d3e3", sz="4"):
        tblPr = table._tbl.tblPr; borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), sz); e.set(qn("w:space"), "0"); e.set(qn("w:color"), color); borders.append(e)
        tblPr.append(borders)

    footer = doc.sections[0].footer; fp = footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run("CS5998 Capstone Project  ·  Milestone 1: Project Definition  ·  Small Models, Big Trust  ·  Page "); fr.font.size = Pt(8); fr.font.color.rgb = INK2
    r = fp.add_run(); r.font.size = Pt(8); r.font.color.rgb = INK2
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin"); r._r.append(f1)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"; r._r.append(it)
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end"); r._r.append(f2)

    for blk in CONTENT:
        kind = blk[0]
        if kind == "meta":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
            r = p.add_run(blk[1]); r.font.size = Pt(9.5); r.font.color.rgb = INK2; r.bold = blk[1].startswith("MSc")
        elif kind == "rule":
            p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
            pPr = p._p.get_or_add_pPr(); pbdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "12"); b.set(qn("w:space"), "1"); b.set(qn("w:color"), BLUE_HEX); pbdr.append(b); pPr.append(pbdr)
        elif kind == "title":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(1)
            r = p.add_run(blk[1]); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = BLUE
        elif kind == "heading":
            p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{blk[1]}  {blk[2]}"); r.bold = True; r.font.size = Pt(13); r.font.color.rgb = BLUE
            pPr = p._p.get_or_add_pPr(); pbdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "6"); b.set(qn("w:space"), "1"); b.set(qn("w:color"), BLUE_HEX); pbdr.append(b); pPr.append(pbdr)
        elif kind == "para":
            p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            for t, bold in blk[1]:
                r = p.add_run(t); r.bold = bold
        elif kind == "figure":
            doc.add_picture(str(blk[1]), width=Cm(blk[2]))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER; doc.paragraphs[-1].paragraph_format.space_after = Pt(0)
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(3)
            r = p.add_run(blk[3]); r.font.size = Pt(9); r.font.color.rgb = INK2; r.italic = True
        elif kind in ("bullets", "numbers"):
            for item in blk[1]:
                p = doc.add_paragraph(style="List Bullet" if kind == "bullets" else "List Number"); p.paragraph_format.space_after = Pt(1.5)
                for tx, bold in item:
                    r = p.add_run(tx); r.bold = bold
        elif kind == "callout":
            t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
            c = t.cell(0, 0); c.width = Cm(17.4); shade(c, "eef3fb"); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            for tx, bold in blk[1]:
                r = p.add_run(tx); r.bold = bold; r.font.size = Pt(10.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(1)
        elif kind == "infostrip":
            items = blk[1]
            t = doc.add_table(rows=1, cols=len(items)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
            for j, (lab, val) in enumerate(items):
                c = t.cell(0, j); c.width = Cm(17.8 / len(items)); shade(c, "eef3fb")
                p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                r = p.add_run(lab.upper()); r.font.size = Pt(7.5); r.font.color.rgb = BLUE; r.bold = True
                p2 = c.add_paragraph(); p2.paragraph_format.space_after = Pt(0)
                r2 = p2.add_run(val); r2.font.size = Pt(9.5)
            set_borders(t, color="ffffff", sz="12")
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "table":
            rows, widths, size = blk[1], blk[2], blk[3]
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
            set_borders(t)
            for i, row in enumerate(rows):
                for j, val in enumerate(row):
                    c = t.cell(i, j); c.width = Cm(widths[j]); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                    r = p.add_run(val); r.font.size = Pt(size); r.bold = (i == 0)
                    if i == 0:
                        shade(c, BLUE_HEX); r.font.color.rgb = RGBColor(0xff, 0xff, 0xff)
                    elif i % 2 == 0:
                        shade(c, "f3f6fb")
            tblPr = t._tbl.tblPr; mar = OxmlElement("w:tblCellMar")
            for side, w in (("top", "15"), ("bottom", "15"), ("left", "60"), ("right", "60")):
                e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), w); e.set(qn("w:type"), "dxa"); mar.append(e)
            tblPr.append(mar)
            doc.add_paragraph().paragraph_format.space_after = Pt(1)
    doc.save(DOCX); print("wrote", DOCX)

# ------------------------------------------------------------------ PDF renderer
def render_pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, HRFlowable
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    # Use Calibri if available on this Mac (Office fonts), else Helvetica
    font, bold = "Helvetica", "Helvetica-Bold"
    for cand in ["/Library/Fonts/Microsoft/Calibri.ttf", "/Applications/Microsoft Word.app/Contents/Resources/DFonts/Calibri.ttf"]:
        if Path(cand).exists():
            pdfmetrics.registerFont(TTFont("Calibri", cand)); pdfmetrics.registerFont(TTFont("Calibri-Bold", cand.replace("Calibri.ttf", "Calibrib.ttf")))
            pdfmetrics.registerFontFamily("Calibri", normal="Calibri", bold="Calibri-Bold", italic="Calibri", boldItalic="Calibri-Bold")
            font, bold = "Calibri", "Calibri-Bold"; break
    blue, ink2 = colors.HexColor("#" + BLUE_HEX), colors.HexColor("#" + INK2_HEX)
    body = ParagraphStyle("body", fontName=font, fontSize=11, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=3)
    cell = ParagraphStyle("cell", fontName=font, fontSize=9.5, leading=11.4)
    cellb = ParagraphStyle("cellb", parent=cell, fontName=bold)
    meta = ParagraphStyle("meta", fontName=font, fontSize=9.5, leading=11.5, alignment=TA_CENTER, textColor=ink2, spaceAfter=2)
    metab = ParagraphStyle("metab", parent=meta, fontName=bold)
    title = ParagraphStyle("title", fontName=bold, fontSize=16, leading=19, alignment=TA_CENTER, textColor=blue, spaceAfter=2, spaceBefore=2)
    head = ParagraphStyle("head", fontName=bold, fontSize=13, leading=15.5, textColor=blue, spaceBefore=7, spaceAfter=0)
    cap = ParagraphStyle("cap", fontName=font, fontSize=9, leading=11, alignment=TA_CENTER, textColor=ink2, spaceAfter=4)

    def runs(parts):
        return "".join(f"<b>{escape(t)}</b>" if b else escape(t) for t, b in parts)

    def footer(canvas, doc_):
        canvas.saveState(); canvas.setFont(font, 8); canvas.setFillColor(ink2)
        canvas.drawCentredString(A4[0] / 2, 0.8 * cm, f"CS5998 Capstone Project  ·  Milestone 1: Project Definition  ·  Small Models, Big Trust  ·  Page {doc_.page}")
        canvas.setStrokeColor(colors.HexColor("#c9d3e3")); canvas.setLineWidth(0.5); canvas.line(1.6 * cm, 1.15 * cm, A4[0] - 1.6 * cm, 1.15 * cm)
        canvas.restoreState()

    story = []
    pending_head = None   # heading flowables held back so they can be kept together with a short following table
    for blk in CONTENT:
        kind = blk[0]
        if pending_head is not None and kind not in ("table", "figure", "bullets", "numbers"):
            story.extend(pending_head); pending_head = None
        if kind == "meta": story.append(Paragraph(escape(blk[1]), metab if blk[1].startswith("MSc") else meta))
        elif kind == "title": story.append(Paragraph(escape(blk[1]), title))
        elif kind == "rule": story.append(HRFlowable(width="100%", thickness=1.2, color=blue, spaceBefore=2, spaceAfter=5))
        elif kind == "infostrip":
            items = blk[1]; lab = ParagraphStyle("lab", fontName=bold, fontSize=7.5, leading=9, textColor=blue)
            val = ParagraphStyle("val", fontName=font, fontSize=9.5, leading=11.5)
            data = [[[Paragraph(escape(l.upper()), lab), Paragraph(escape(v), val)] for l, v in items]]
            t = Table(data, colWidths=[17.8 * cm / len(items)] * len(items))
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef3fb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                   ("LINEAFTER", (0, 0), (-2, -1), 1.5, colors.white)]))
            story.append(t); story.append(Spacer(1, 6))
        elif kind == "heading":
            pending_head = [Paragraph(f"{blk[1]}&nbsp;&nbsp;{escape(blk[2])}", head),
                            HRFlowable(width="100%", thickness=0.7, color=blue, spaceBefore=1, spaceAfter=3)]
        elif kind == "para": story.append(Paragraph(runs(blk[1]), body))
        elif kind in ("bullets", "numbers"):
            ls = ParagraphStyle("lst", parent=body, leftIndent=18 if kind == "numbers" else 14, bulletIndent=3, spaceAfter=2)
            paras = [Paragraph(runs(item), ls, bulletText=(f"{i}." if kind == "numbers" else "•")) for i, item in enumerate(blk[1], 1)]
            if pending_head is not None:
                story.append(KeepTogether(pending_head + paras[:1])); story.extend(paras[1:]); pending_head = None
            else:
                story.extend(paras)
        elif kind == "callout":
            cs2 = ParagraphStyle("callout", parent=body, fontSize=10.5, leading=12.8, spaceAfter=0)
            t = Table([[Paragraph(runs(blk[1]), cs2)]], colWidths=[17.8 * cm])
            t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, blue), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef3fb")),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                                   ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            if pending_head is not None: story.extend(pending_head); pending_head = None
            story.append(t); story.append(Spacer(1, 4))
        elif kind == "figure":
            from PIL import Image as PILImage
            w, h = PILImage.open(blk[1]).size; width = blk[2] * cm
            img = [Image(str(blk[1]), width=width, height=width * h / w), Paragraph(f"<i>{escape(blk[3])}</i>", cap)]
            if pending_head is not None:
                story.append(KeepTogether(pending_head + img)); pending_head = None
            else:
                story.append(KeepTogether(img))
        elif kind == "table":
            rows, widths, size = blk[1], blk[2], blk[3]
            cs = ParagraphStyle("c", parent=cell, fontSize=size, leading=size + 1.7); cbs = ParagraphStyle("cb", parent=cs, fontName=bold)
            hs = ParagraphStyle("h", parent=cbs, textColor=colors.white)
            data = [[Paragraph(escape(v), hs if i == 0 else cs) for v in row] for i, row in enumerate(rows)]
            t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
            style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d3e3")),
                     ("BACKGROUND", (0, 0), (-1, 0), blue),
                     ("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                     ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
            for i in range(2, len(rows), 2): style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f6fb")))
            t.setStyle(TableStyle(style))
            if pending_head is not None and len(rows) <= 4:
                story.append(KeepTogether(pending_head + [t])); pending_head = None
            else:
                if pending_head is not None: story.extend(pending_head); pending_head = None
                story.append(t)
            story.append(Spacer(1, 4))
    pdf = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                            title="CS5998 Project Definition - Evidence-Grounded Generative Recommendation", author="Ahsan Shamsudeen")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer); print("wrote", PDF)

if __name__ == "__main__":
    render_docx(); render_pdf()
    out = subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True).stdout
    print([l for l in out.splitlines() if l.startswith("Pages")][0])
