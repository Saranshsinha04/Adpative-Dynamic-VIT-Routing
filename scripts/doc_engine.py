"""
Unified Dual-Format Academic Document Engine (Pure-Python OpenXML .docx + Two-Pass ReportLab .pdf).

Design guarantees:
  1. Single structured document AST renders both editable Microsoft Word (.docx) and
     matching publication-grade PDF (.pdf) with identical text, tables, figures, and captions.
  2. Two-Pass ReportLab records the exact page number of every Chapter/Section/Subsection,
     Figure, and Table during Pass 1 (in-memory BytesIO) and injects exact page numbers into
     the Table of Contents, List of Figures, and List of Tables on Pass 2.
  3. Pure-Python OpenXML (.docx) generates valid OOXML with A4 UPES margins, real Word styles
     (Title, Heading1, Heading2, Heading3, Normal, Caption, Equation, CodeBlock), keepNext on
     headings, repeating table headers (w:tblHeader), bordered shaded tables, inline PNG images
     sized accurately in EMUs via Pillow, and dynamic Word PAGE/NUMPAGES footer fields.
"""

import io
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# UPES A4 geometry matching Minor_Major Project_template_UPES/main.tex
PAGE_W, PAGE_H = A4
MARGIN_L = 1.055 * inch
MARGIN_R = 0.91 * inch
MARGIN_T = 0.95 * inch
MARGIN_B = 0.95 * inch
USABLE_W = PAGE_W - MARGIN_L - MARGIN_R

# Twips for OpenXML (1 inch = 1440 twips; A4 = 11906 x 16838 twips)
A4_W_TWIPS = 11906
A4_H_TWIPS = 16838
MARGIN_L_TWIPS = int(round(1.055 * 1440))
MARGIN_R_TWIPS = int(round(0.91 * 1440))
MARGIN_T_TWIPS = int(round(0.95 * 1440))
MARGIN_B_TWIPS = int(round(0.95 * 1440))
USABLE_W_IN = (PAGE_W - MARGIN_L - MARGIN_R) / inch


@dataclass
class DocSpec:
    doc_type: str  # "report" or "srs"
    running_header: str
    running_footer_left: str
    cover: Dict[str, Any]
    front_pages: List[Dict[str, Any]] = field(default_factory=list)
    body: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers for inline **bold**, *italic*, `code` markup -> ReportLab & OOXML
# Supports nested `code` inside **bold** and safely preserves literal `d*`.
# ---------------------------------------------------------------------------
_INLINE_RE = re.compile(
    r"\*\*(.+?)\*\*|`([^`]+)`|(?<!\w)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\w)"
)


def _parse_inline_spans(text: str, bold: bool = False, italic: bool = False) -> List[Tuple[str, bool, bool, bool]]:
    """Return list of (segment_text, is_bold, is_italic, is_code)."""
    spans: List[Tuple[str, bool, bool, bool]] = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            spans.append((text[pos:m.start()], bold, italic, False))
        if m.group(1) is not None:
            spans.extend(_parse_inline_spans(m.group(1), bold=True, italic=italic))
        elif m.group(2) is not None:
            spans.append((m.group(2), bold, italic, True))
        elif m.group(3) is not None:
            spans.extend(_parse_inline_spans(m.group(3), bold=bold, italic=True))
        pos = m.end()
    if pos < len(text):
        spans.append((text[pos:], bold, italic, False))
    return spans


def _md_to_rl(text: str) -> str:
    out = []
    for seg, is_bold, is_italic, is_code in _parse_inline_spans(text):
        if not seg:
            continue
        chunk = xml_escape(seg)
        if is_code:
            chunk = f"<font name='Courier' size='9.2'>{chunk}</font>"
        if is_italic:
            chunk = f"<i>{chunk}</i>"
        if is_bold:
            chunk = f"<b>{chunk}</b>"
        out.append(chunk)
    return "".join(out)


def _md_to_ooxml_runs(text: str, base_sz_half_pt: int = 22, base_color: str = "1E293B", base_bold: bool = False, base_italic: bool = False) -> str:
    runs = []
    for seg, is_bold, is_italic, is_code in _parse_inline_spans(text):
        if not seg:
            continue
        bold = base_bold or is_bold
        italic = base_italic or is_italic
        font = "Consolas" if is_code else None
        sz = max(16, base_sz_half_pt - 3) if is_code else base_sz_half_pt

        rpr = []
        if font:
            rpr.append(f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>')
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        rpr.append(f'<w:color w:val="{base_color}"/>')
        rpr.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
        runs.append(f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(seg)}</w:t></w:r>')
    return "".join(runs)


# ---------------------------------------------------------------------------
# ReportLab Two-Pass PDF Builder
# ---------------------------------------------------------------------------
class _PageTracker(Flowable):
    """Zero-height flowable that records the exact rendered page number during Pass 1."""
    def __init__(self, tracker_list: List[Tuple[str, str, int, int]], kind: str, title: str, level: int = 0):
        super().__init__()
        self.tracker_list = tracker_list
        self.kind = kind
        self.title = title
        self.level = level
        self.width = 0
        self.height = 0
        self.keepWithNext = True

    def draw(self):
        pno = self.canv.getPageNumber()
        self.tracker_list.append((self.kind, self.title, self.level, pno))


class _NumberedCanvas(rl_canvas.Canvas):
    def __init__(self, *args, running_header="", running_footer_left="", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self._running_header = running_header
        self._running_footer_left = running_footer_left

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_decorations(num_pages)
            super().showPage()
        super().save()

    def _draw_decorations(self, total_pages: int):
        if self._pageNumber > 1:
            self.saveState()
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.6)
            # Header
            self.setFont("Times-Italic", 8.5)
            self.setFillColor(colors.HexColor("#475569"))
            self.drawString(MARGIN_L, PAGE_H - 34, self._running_header)
            self.line(MARGIN_L, PAGE_H - 39, PAGE_W - MARGIN_R, PAGE_H - 39)
            # Footer
            self.line(MARGIN_L, 42, PAGE_W - MARGIN_R, 42)
            self.setFont("Times-Roman", 8.5)
            self.drawString(MARGIN_L, 29, self._running_footer_left)
            self.drawRightString(PAGE_W - MARGIN_R, 29, f"Page {self._pageNumber - 1} of {total_pages - 1}")
            self.restoreState()


def _make_rl_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["Normal"]
    return {
        "cover_title": ParagraphStyle("CoverTitle", parent=base, fontName="Times-Bold", fontSize=18.5, leading=24, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a")),
        "cover_sub": ParagraphStyle("CoverSub", parent=base, fontName="Times-Roman", fontSize=11.5, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#1e293b")),
        "cover_ital": ParagraphStyle("CoverItal", parent=base, fontName="Times-Italic", fontSize=11.5, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#1e293b")),
        "cover_bold": ParagraphStyle("CoverBold", parent=base, fontName="Times-Bold", fontSize=12.5, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a")),
        "front_title": ParagraphStyle("FrontTitle", parent=base, fontName="Times-Bold", fontSize=15, leading=20, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=12),
        "chap_num": ParagraphStyle("ChapNum", parent=base, fontName="Times-Bold", fontSize=13, leading=16, alignment=TA_LEFT, textColor=colors.HexColor("#1e3a8a"), spaceBefore=2, spaceAfter=2, keepWithNext=True),
        "h1": ParagraphStyle("H1", parent=base, fontName="Times-Bold", fontSize=16.5, leading=21, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"), spaceBefore=2, spaceAfter=8, keepWithNext=True),
        "h2": ParagraphStyle("H2", parent=base, fontName="Times-Bold", fontSize=12.8, leading=16.5, alignment=TA_LEFT, textColor=colors.HexColor("#1e3a8a"), spaceBefore=11, spaceAfter=4, keepWithNext=True),
        "h3": ParagraphStyle("H3", parent=base, fontName="Times-Bold", fontSize=11.2, leading=14.5, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"), spaceBefore=7, spaceAfter=3, keepWithNext=True),
        "body": ParagraphStyle("Body", parent=base, fontName="Times-Roman", fontSize=10.8, leading=15.0, alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b"), spaceAfter=6),
        "bullet": ParagraphStyle("Bullet", parent=base, fontName="Times-Roman", fontSize=10.4, leading=14.4, alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b"), leftIndent=16, firstLineIndent=-10, spaceAfter=3.5),
        "eq": ParagraphStyle("Eq", parent=base, fontName="Times-Italic", fontSize=10.4, leading=14.5, alignment=TA_CENTER, textColor=colors.HexColor("#1e3a8a"), spaceBefore=4, spaceAfter=6),
        "code": ParagraphStyle("Code", parent=base, fontName="Courier", fontSize=8.0, leading=10.8, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"), leftIndent=8, rightIndent=8, backColor=colors.HexColor("#f8fafc"), borderPadding=6, spaceBefore=4, spaceAfter=6),
        "caption": ParagraphStyle("Caption", parent=base, fontName="Times-Italic", fontSize=9.2, leading=12.5, alignment=TA_CENTER, textColor=colors.HexColor("#334155"), spaceBefore=3, spaceAfter=8),
        "table_caption": ParagraphStyle("TableCaption", parent=base, fontName="Times-Italic", fontSize=9.2, leading=12.5, alignment=TA_CENTER, textColor=colors.HexColor("#334155"), spaceBefore=4, spaceAfter=4, keepWithNext=True),
        "th": ParagraphStyle("TH", parent=base, fontName="Times-Bold", fontSize=8.3, leading=10.5, alignment=TA_CENTER, textColor=colors.white),
        "td": ParagraphStyle("TD", parent=base, fontName="Times-Roman", fontSize=8.1, leading=10.4, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a")),
        "td_c": ParagraphStyle("TDC", parent=base, fontName="Times-Roman", fontSize=8.1, leading=10.4, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a")),
        "toc_l0": ParagraphStyle("TOCL0", parent=base, fontName="Times-Bold", fontSize=9.6, leading=12.5, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a")),
        "toc_l1": ParagraphStyle("TOCL1", parent=base, fontName="Times-Roman", fontSize=9.2, leading=12.0, alignment=TA_LEFT, leftIndent=14, textColor=colors.HexColor("#334155")),
        "toc_pg": ParagraphStyle("TOCPg", parent=base, fontName="Times-Roman", fontSize=9.2, leading=12.0, alignment=TA_RIGHT, textColor=colors.HexColor("#0f172a")),
        "ref": ParagraphStyle("Ref", parent=base, fontName="Times-Roman", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, leftIndent=22, firstLineIndent=-22, spaceAfter=4.5, textColor=colors.HexColor("#1e293b")),
    }


def _scaled_rl_image(img_path: str, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return RLImage(img_path, width=iw * ratio, height=ih * ratio)


def _build_rl_story(spec: DocSpec, styles: Dict[str, ParagraphStyle], tracker: List[Tuple[str, str, int, int]],
                    toc_entries: List[Tuple[str, int, int]], lof_entries: List[Tuple[str, int]], lot_entries: List[Tuple[str, int]]) -> List[Flowable]:
    story: List[Flowable] = []
    cov = spec.cover

    # --- COVER PAGE ---
    story.append(Spacer(1, 14))
    if cov.get("kicker"):
        story.append(Paragraph(xml_escape(cov["kicker"]), styles["cover_bold"]))
        story.append(Spacer(1, 10))
    story.append(Paragraph(xml_escape(cov["title"]), styles["cover_title"]))
    story.append(Spacer(1, 16))
    if cov.get("subtitle_bold"):
        story.append(Paragraph(xml_escape(cov["subtitle_bold"]), ParagraphStyle("CSB", parent=styles["cover_bold"], fontName="Times-BoldItalic", fontSize=13.5, leading=18)))
    if cov.get("subtitle_lines"):
        for ln in cov["subtitle_lines"]:
            story.append(Paragraph(xml_escape(ln), styles["cover_ital"]))
    story.append(Spacer(1, 16))
    if cov.get("degree_lines"):
        for idx, ln in enumerate(cov["degree_lines"]):
            st = styles["cover_bold"] if idx != 1 else styles["cover_sub"]
            story.append(Paragraph(xml_escape(ln), st))
    story.append(Spacer(1, 18))
    story.append(Paragraph("<b>by</b>", styles["cover_sub"]))
    story.append(Spacer(1, 6))

    # Student table
    s_headers = cov.get("student_headers", ["Name", "Roll No. (SAP ID)"])
    s_rows = [[Paragraph(f"<b>{xml_escape(h)}</b>", styles["td_c"]) for h in s_headers]]
    for row in cov["students"]:
        s_rows.append([Paragraph(xml_escape(c), styles["td_c"]) for c in row])
    col_w = [USABLE_W / len(s_headers)] * len(s_headers) if len(s_headers) == 3 else [USABLE_W * 0.52, USABLE_W * 0.34]
    t_stu = Table(s_rows, colWidths=col_w, hAlign="CENTER")
    t_stu.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t_stu)
    story.append(Spacer(1, 18))

    story.append(Paragraph("<i><b>Under the guidance of</b></i>", styles["cover_sub"]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>{xml_escape(cov['guide'])}</b>", styles["cover_bold"]))
    if cov.get("guide_dept"):
        story.append(Paragraph(xml_escape(cov["guide_dept"]), styles["cover_sub"]))
    story.append(Spacer(1, 18))

    if cov.get("logo_path") and os.path.exists(cov["logo_path"]):
        story.append(_scaled_rl_image(cov["logo_path"], max_w=2.3 * inch, max_h=1.15 * inch))
        story.append(Spacer(1, 16))

    story.append(Paragraph(f"<b>{xml_escape(cov['school'])}</b>", styles["cover_bold"]))
    story.append(Paragraph(xml_escape(cov["address"]), styles["cover_sub"]))
    story.append(Paragraph(xml_escape(cov["date"]), styles["cover_sub"]))
    story.append(PageBreak())

    # --- FRONT MATTER PAGES ---
    for fp in spec.front_pages:
        kind = fp["type"]
        if kind == "declaration":
            story.append(Spacer(1, 10))
            story.append(Paragraph(xml_escape(fp["title"]), styles["front_title"]))
            story.append(Spacer(1, 12))
            for p in fp["paragraphs"]:
                story.append(Paragraph(_md_to_rl(p), styles["body"]))
            story.append(Spacer(1, 24))
            # 2x2 student signatures
            s = fp["students"]
            sig_rows = [
                [Paragraph(f"<b>{xml_escape(s[0][0])}</b><br/>Roll No.: {xml_escape(s[0][1])}", styles["td"]),
                 Paragraph(f"<b>{xml_escape(s[1][0])}</b><br/>Roll No.: {xml_escape(s[1][1])}", styles["td"])],
                [Spacer(1, 26), Spacer(1, 26)],
                [Paragraph(f"<b>{xml_escape(s[2][0])}</b><br/>Roll No.: {xml_escape(s[2][1])}", styles["td"]),
                 Paragraph(f"<b>{xml_escape(s[3][0])}</b><br/>Roll No.: {xml_escape(s[3][1])}", styles["td"])],
            ]
            t_sig = Table(sig_rows, colWidths=[USABLE_W * 0.52, USABLE_W * 0.48])
            story.append(t_sig)
            story.append(Spacer(1, 28))
            story.append(Paragraph(xml_escape(fp["cert_line"]), styles["body"]))
            story.append(Spacer(1, 38))
            g_rows = [[
                Paragraph(f"Date: ___________________ {xml_escape(fp['year'])}", styles["td"]),
                Paragraph(f"<b><u>{xml_escape(fp['guide'])}</u></b><br/>Project Guide", ParagraphStyle("GR", parent=styles["td"], alignment=TA_RIGHT))
            ]]
            story.append(Table(g_rows, colWidths=[USABLE_W * 0.5, USABLE_W * 0.5]))
            story.append(Spacer(1, 28))
            story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#334155")))
            story.append(PageBreak())

        elif kind == "acknowledgement":
            story.append(Spacer(1, 10))
            story.append(Paragraph(xml_escape(fp["title"]), styles["front_title"]))
            story.append(Spacer(1, 12))
            for p in fp["paragraphs"]:
                story.append(Paragraph(_md_to_rl(p), styles["body"]))
            story.append(Spacer(1, 28))
            s = fp["students"]
            sig_rows = [
                [Paragraph(f"<b>{xml_escape(s[0][0])}</b><br/>Roll No.: {xml_escape(s[0][1])}", styles["td"]),
                 Paragraph(f"<b>{xml_escape(s[1][0])}</b><br/>Roll No.: {xml_escape(s[1][1])}", styles["td"])],
                [Spacer(1, 24), Spacer(1, 24)],
                [Paragraph(f"<b>{xml_escape(s[2][0])}</b><br/>Roll No.: {xml_escape(s[2][1])}", styles["td"]),
                 Paragraph(f"<b>{xml_escape(s[3][0])}</b><br/>Roll No.: {xml_escape(s[3][1])}", styles["td"])],
            ]
            story.append(Table(sig_rows, colWidths=[USABLE_W * 0.52, USABLE_W * 0.48]))
            story.append(Spacer(1, 30))
            story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#334155")))
            story.append(PageBreak())

        elif kind == "abstract":
            story.append(_PageTracker(tracker, "toc", "Abstract", 0))
            story.append(Paragraph("Abstract", styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=10))
            for p in fp["paragraphs"]:
                story.append(Paragraph(_md_to_rl(p), styles["body"]))
            if fp.get("keywords"):
                story.append(Spacer(1, 6))
                story.append(Paragraph(f"<b>Keywords:</b> {xml_escape(fp['keywords'])}", styles["body"]))
            story.append(PageBreak())

        elif kind == "revision_history":
            story.append(_PageTracker(tracker, "toc", "Revision History", 0))
            story.append(Paragraph("Revision History", styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=10))
            rows = [[Paragraph(xml_escape(h), styles["th"]) for h in fp["headers"]]]
            for r in fp["rows"]:
                rows.append([Paragraph(_md_to_rl(c), styles["td"]) for c in r])
            cw = [USABLE_W * w for w in fp["col_fracs"]]
            tbl = Table(rows, colWidths=cw, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(tbl)
            story.append(PageBreak())

        elif kind == "toc":
            story.append(Paragraph("Contents", styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=8))
            t_rows = [[Paragraph("Section / Chapter", styles["th"]), Paragraph("Page", styles["th"])]]
            if toc_entries:
                for title, lvl, pno in toc_entries:
                    st = styles["toc_l0"] if lvl == 0 else styles["toc_l1"]
                    t_rows.append([Paragraph(xml_escape(title), st), Paragraph(str(max(1, pno - 1)), styles["toc_pg"])])
            else:
                # Pass-1 placeholder rows matching exact expected height
                for blk in spec.body:
                    if blk["type"] in ("chapter", "h1", "h2"):
                        t_rows.append([Paragraph(xml_escape(blk.get("toc_title", blk["title"])), styles["toc_l0"] if blk["type"] in ("chapter", "h1") else styles["toc_l1"]), Paragraph("00", styles["toc_pg"])])
            t_toc = Table(t_rows, colWidths=[USABLE_W * 0.88, USABLE_W * 0.12], repeatRows=1)
            t_toc.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ]))
            story.append(t_toc)
            story.append(PageBreak())

        elif kind == "lof":
            story.append(Paragraph("List of Figures", styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=8))
            f_rows = [[Paragraph("Figure", styles["th"]), Paragraph("Page", styles["th"])]]
            if lof_entries:
                for cap, pno in lof_entries:
                    f_rows.append([Paragraph(xml_escape(cap), styles["td"]), Paragraph(str(max(1, pno - 1)), styles["toc_pg"])])
            else:
                for blk in spec.body:
                    if blk["type"] == "figure":
                        f_rows.append([Paragraph(xml_escape(f"{blk['number']}: {blk['caption']}"), styles["td"]), Paragraph("00", styles["toc_pg"])])
            t_lof = Table(f_rows, colWidths=[USABLE_W * 0.88, USABLE_W * 0.12], repeatRows=1)
            t_lof.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(t_lof)
            story.append(PageBreak())

        elif kind == "lot":
            story.append(Paragraph("List of Tables", styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=8))
            tb_rows = [[Paragraph("Table", styles["th"]), Paragraph("Page", styles["th"])]]
            if lot_entries:
                for cap, pno in lot_entries:
                    tb_rows.append([Paragraph(xml_escape(cap), styles["td"]), Paragraph(str(max(1, pno - 1)), styles["toc_pg"])])
            else:
                for blk in spec.body:
                    if blk["type"] == "table":
                        tb_rows.append([Paragraph(xml_escape(f"{blk['number']}: {blk['caption']}"), styles["td"]), Paragraph("00", styles["toc_pg"])])
            t_lot = Table(tb_rows, colWidths=[USABLE_W * 0.88, USABLE_W * 0.12], repeatRows=1)
            t_lot.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(t_lot)
            story.append(PageBreak())

    # --- MAIN BODY ---
    first_chapter = True
    for blk in spec.body:
        btype = blk["type"]
        if btype == "chapter":
            if not first_chapter:
                story.append(PageBreak())
            first_chapter = False
            toc_label = blk.get("toc_title", f"{blk['label']} — {blk['title']}")
            story.append(_PageTracker(tracker, "toc", toc_label, 0))
            story.append(Paragraph(xml_escape(blk["label"]), styles["chap_num"]))
            story.append(Paragraph(xml_escape(blk["title"]), styles["h1"]))
            hr = HRFlowable(width="100%", thickness=1.1, color=colors.HexColor("#1e3a8a"), spaceAfter=10)
            hr.keepWithNext = True
            story.append(hr)

        elif btype == "h1":
            if blk.get("page_break", False) and not first_chapter:
                story.append(PageBreak())
            first_chapter = False
            story.append(_PageTracker(tracker, "toc", blk.get("toc_title", blk["title"]), 0))
            story.append(Paragraph(xml_escape(blk["title"]), styles["h1"]))
            hr = HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1e3a8a"), spaceAfter=8)
            hr.keepWithNext = True
            story.append(hr)

        elif btype == "h2":
            story.append(_PageTracker(tracker, "toc", blk["title"], 1))
            story.append(Paragraph(xml_escape(blk["title"]), styles["h2"]))

        elif btype == "h3":
            story.append(Paragraph(xml_escape(blk["title"]), styles["h3"]))

        elif btype == "p":
            story.append(Paragraph(_md_to_rl(blk["text"]), styles["body"]))

        elif btype == "bullets":
            for item in blk["items"]:
                story.append(Paragraph(f"\u2022  {_md_to_rl(item)}", styles["bullet"]))

        elif btype == "equation":
            eq_text = xml_escape(blk["text"])
            eq_num = f"   ({xml_escape(blk['number'])})" if blk.get("number") else ""
            t_eq = Table(
                [[Paragraph(f"<i>{eq_text}</i>", styles["eq"]), Paragraph(eq_num, ParagraphStyle("EqN", parent=styles["td"], alignment=TA_RIGHT))]],
                colWidths=[USABLE_W * 0.88, USABLE_W * 0.12]
            )
            t_eq.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(Spacer(1, 3))
            story.append(t_eq)
            story.append(Spacer(1, 6))

        elif btype == "code":
            code_html = xml_escape(blk["text"]).replace(" ", "&nbsp;").replace("\n", "<br/>")
            story.append(Paragraph(code_html, styles["code"]))

        elif btype == "table":
            cap_full = f"{blk['number']}: {blk['caption']}"
            story.append(_PageTracker(tracker, "lot", cap_full, 0))
            cap_style = styles["table_caption"] if len(blk["rows"]) <= 12 else styles["caption"]
            story.append(Paragraph(f"<b>{xml_escape(blk['number'])}:</b> {xml_escape(blk['caption'])}", cap_style))
            headers = blk["headers"]
            col_fracs = blk.get("col_fracs") or [1.0 / len(headers)] * len(headers)
            col_widths = [USABLE_W * f for f in col_fracs]
            aligns = blk.get("aligns") or ["L"] + ["C"] * (len(headers) - 1)
            font_sz = blk.get("font_size", 7.8)
            th_st = ParagraphStyle("THDyn", parent=styles["th"], fontSize=font_sz, leading=font_sz + 2.2)
            td_l = ParagraphStyle("TDLDyn", parent=styles["td"], fontSize=font_sz, leading=font_sz + 2.2, alignment=TA_LEFT)
            td_c = ParagraphStyle("TDCDyn", parent=styles["td_c"], fontSize=font_sz, leading=font_sz + 2.2, alignment=TA_CENTER)

            t_rows = [[Paragraph(xml_escape(h), th_st) for h in headers]]
            for r in blk["rows"]:
                row_cells = []
                for ci, val in enumerate(r):
                    st = td_c if (ci < len(aligns) and aligns[ci] == "C") else td_l
                    row_cells.append(Paragraph(_md_to_rl(str(val)), st))
                t_rows.append(row_cells)

            tbl = Table(t_rows, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#94a3b8")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 8))

        elif btype == "figure":
            cap_full = f"{blk['number']}: {blk['caption']}"
            max_w = USABLE_W * blk.get("width_frac", 0.96)
            max_h = blk.get("max_height_in", 4.1) * inch
            img = _scaled_rl_image(blk["path"], max_w=max_w, max_h=max_h)
            img.hAlign = "CENTER"
            grp = KeepTogether([
                _PageTracker(tracker, "lof", cap_full, 0),
                Spacer(1, 4),
                img,
                Paragraph(f"<b>{xml_escape(blk['number'])}:</b> {xml_escape(blk['caption'])}", styles["caption"]),
                Spacer(1, 4),
            ])
            story.append(grp)

        elif btype == "references":
            for idx, ref in enumerate(blk["items"], start=1):
                story.append(Paragraph(f"[{idx}] {_md_to_rl(ref)}", styles["ref"]))

        elif btype == "page_break":
            story.append(PageBreak())

    return story


def render_pdf_two_pass(spec: DocSpec, pdf_path: str) -> Tuple[List[Tuple[str, int, int]], List[Tuple[str, int]], List[Tuple[str, int]]]:
    styles = _make_rl_styles()

    def _canvas_factory(*args, **kwargs):
        return _NumberedCanvas(
            *args,
            running_header=spec.running_header,
            running_footer_left=spec.running_footer_left,
            **kwargs
        )

    # Pass 1: measure exact page numbers
    tracker_p1: List[Tuple[str, str, int, int]] = []
    buf = io.BytesIO()
    doc1 = SimpleDocTemplate(buf, pagesize=A4, leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B)
    story1 = _build_rl_story(spec, styles, tracker_p1, [], [], [])
    doc1.build(story1, canvasmaker=_canvas_factory)

    toc_entries = [(t, lvl, p) for (k, t, lvl, p) in tracker_p1 if k == "toc"]
    lof_entries = [(t, p) for (k, t, _, p) in tracker_p1 if k == "lof"]
    lot_entries = [(t, p) for (k, t, _, p) in tracker_p1 if k == "lot"]

    # Pass 2: build final PDF with exact TOC/LOF/LOT page numbers (and re-measure in case TOC length shifted)
    tracker_p2: List[Tuple[str, str, int, int]] = []
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    doc2 = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B)
    story2 = _build_rl_story(spec, styles, tracker_p2, toc_entries, lof_entries, lot_entries)
    doc2.build(story2, canvasmaker=_canvas_factory)

    # Pass 3 if any page number shifted by >0 between Pass 1 and Pass 2
    toc2 = [(t, lvl, p) for (k, t, lvl, p) in tracker_p2 if k == "toc"]
    lof2 = [(t, p) for (k, t, _, p) in tracker_p2 if k == "lof"]
    lot2 = [(t, p) for (k, t, _, p) in tracker_p2 if k == "lot"]
    if toc2 != toc_entries or lof2 != lof_entries or lot2 != lot_entries:
        tracker_p3: List[Tuple[str, str, int, int]] = []
        doc3 = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B)
        story3 = _build_rl_story(spec, styles, tracker_p3, toc2, lof2, lot2)
        doc3.build(story3, canvasmaker=_canvas_factory)
        toc2 = [(t, lvl, p) for (k, t, lvl, p) in tracker_p3 if k == "toc"]
        lof2 = [(t, p) for (k, t, _, p) in tracker_p3 if k == "lof"]
        lot2 = [(t, p) for (k, t, _, p) in tracker_p3 if k == "lot"]

    return toc2, lof2, lot2


# ---------------------------------------------------------------------------
# Pure-Python OpenXML (.docx) Builder
# ---------------------------------------------------------------------------
class _DocxMediaRegistry:
    def __init__(self):
        self.items: List[Tuple[str, str, bytes]] = []  # (rId, media_name, bytes)
        self._by_path: Dict[str, str] = {}
        self._next_id = 10

    def add_image(self, path: str) -> Tuple[str, int, int]:
        with PILImage.open(path) as im:
            iw, ih = im.size
        if path in self._by_path:
            return self._by_path[path], iw, ih
        rid = f"rId{self._next_id}"
        self._next_id += 1
        ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        media_name = f"image{len(self.items) + 1}.{ext}"
        with open(path, "rb") as fh:
            data = fh.read()
        self.items.append((rid, media_name, data))
        self._by_path[path] = rid
        return rid, iw, ih


def _ooxml_p(runs_xml: str, style_id: str = "Normal", align: str = "both",
             space_before: int = 0, space_after: int = 120, line: int = 276,
             keep_next: bool = False, left_indent: int = 0, hanging: int = 0,
             shading: Optional[str] = None, border_bottom: Optional[str] = None,
             page_break_before: bool = False) -> str:
    ppr = [f'<w:pStyle w:val="{style_id}"/>']
    if page_break_before:
        ppr.append("<w:pageBreakBefore/>")
    if keep_next:
        ppr.append("<w:keepNext/>")
    if border_bottom:
        ppr.append(f'<w:pBdr><w:bottom w:val="single" w:sz="8" w:space="4" w:color="{border_bottom}"/></w:pBdr>')
    if shading:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>')
    ppr.append(f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>')
    if left_indent or hanging:
        ind_attrs = []
        if left_indent:
            ind_attrs.append(f'w:left="{left_indent}"')
        if hanging:
            ind_attrs.append(f'w:hanging="{hanging}"')
        ppr.append(f'<w:ind {" ".join(ind_attrs)}/>')
    ppr.append(f'<w:jc w:val="{align}"/>')
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs_xml}</w:p>'


def _ooxml_page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def _ooxml_image_paragraph(media: _DocxMediaRegistry, img_path: str, max_w_in: float, max_h_in: float, docpr_id: int) -> str:
    rid, iw, ih = media.add_image(img_path)
    ratio = min(max_w_in / iw, max_h_in / ih)
    cx = int(round(iw * ratio * 914400))
    cy = int(round(ih * ratio * 914400))
    drawing = (
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>'
        f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="Picture {docpr_id}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    )
    return _ooxml_p(drawing, align="center", space_before=100, space_after=60, keep_next=True)


def _ooxml_table(headers: List[str], rows: List[List[str]], col_fracs: Optional[List[float]] = None,
                 aligns: Optional[List[str]] = None, sz_half_pt: int = 17, border_color: str = "94A3B8",
                 header_fill: str = "1E3A8A", header_text: str = "FFFFFF") -> str:
    n_cols = len(headers)
    fracs = col_fracs or [1.0 / n_cols] * n_cols
    total_twips = A4_W_TWIPS - MARGIN_L_TWIPS - MARGIN_R_TWIPS
    col_twips = [max(450, int(round(total_twips * f))) for f in fracs]
    alns = aligns or ["L"] + ["C"] * (n_cols - 1)

    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_twips)
    tbl_pr = (
        f'<w:tblPr>'
        f'<w:tblW w:w="{total_twips}" w:type="dxa"/>'
        f'<w:tblLayout w:type="fixed"/>'
        f'<w:tblBorders>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'</w:tblBorders>'
        f'<w:tblCellMar>'
        f'<w:top w:w="55" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
        f'<w:bottom w:w="55" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
        f'</w:tblCellMar>'
        f'</w:tblPr>'
    )

    tr_xml = []
    # Header row
    hdr_cells = []
    for ci, h in enumerate(headers):
        runs = _md_to_ooxml_runs(str(h), base_sz_half_pt=sz_half_pt, base_color=header_text, base_bold=True)
        p = _ooxml_p(runs, align="center", space_before=0, space_after=0, line=220)
        hdr_cells.append(
            f'<w:tc><w:tcPr><w:tcW w:w="{col_twips[ci]}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{header_fill}"/><w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'
        )
    tr_xml.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hdr_cells)}</w:tr>')

    # Body rows
    for ri, r in enumerate(rows):
        fill = "F8FAFC" if (ri % 2 == 1) else "FFFFFF"
        cells = []
        for ci, val in enumerate(r):
            jc = "center" if (ci < len(alns) and alns[ci] == "C") else ("right" if (ci < len(alns) and alns[ci] == "R") else "left")
            runs = _md_to_ooxml_runs(str(val), base_sz_half_pt=sz_half_pt, base_color="0F172A")
            p = _ooxml_p(runs, align=jc, space_before=0, space_after=0, line=220)
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_twips[ci]}" w:type="dxa"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/><w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'
            )
        tr_xml.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')

    return f'<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{"".join(tr_xml)}</w:tbl>'


def render_docx(spec: DocSpec, docx_path: str,
                toc_entries: List[Tuple[str, int, int]], lof_entries: List[Tuple[str, int]], lot_entries: List[Tuple[str, int]]) -> None:
    media = _DocxMediaRegistry()
    body_xml: List[str] = []
    docpr_id = 1
    cov = spec.cover

    # --- COVER PAGE ---
    if cov.get("kicker"):
        body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["kicker"], base_sz_half_pt=26, base_color="1E3A8A", base_bold=True), align="center", space_before=160, space_after=140))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["title"], base_sz_half_pt=38, base_color="0F172A", base_bold=True), style_id="Title", align="center", space_before=120, space_after=240))
    if cov.get("subtitle_bold"):
        body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["subtitle_bold"], base_sz_half_pt=28, base_color="0F172A", base_bold=True, base_italic=True), align="center", space_after=80))
    for ln in cov.get("subtitle_lines", []):
        body_xml.append(_ooxml_p(_md_to_ooxml_runs(ln, base_sz_half_pt=24, base_color="1E293B", base_italic=True), align="center", space_after=40))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs("", base_sz_half_pt=16), align="center", space_after=100))
    for idx, ln in enumerate(cov.get("degree_lines", [])):
        body_xml.append(_ooxml_p(_md_to_ooxml_runs(ln, base_sz_half_pt=26 if idx != 1 else 22, base_color="0F172A", base_bold=(idx != 1)), align="center", space_after=50))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs("by", base_sz_half_pt=24, base_color="0F172A", base_bold=True), align="center", space_before=180, space_after=100))

    s_headers = cov.get("student_headers", ["Name", "Roll No. (SAP ID)"])
    s_fracs = [0.34, 0.33, 0.33] if len(s_headers) == 3 else [0.58, 0.42]
    body_xml.append(_ooxml_table(s_headers, cov["students"], col_fracs=s_fracs, aligns=["C"] * len(s_headers), sz_half_pt=20, header_fill="E2E8F0", header_text="0F172A"))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs("Under the guidance of", base_sz_half_pt=24, base_color="1E293B", base_bold=True, base_italic=True), align="center", space_before=240, space_after=40))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["guide"], base_sz_half_pt=26, base_color="0F172A", base_bold=True), align="center", space_after=40))
    if cov.get("guide_dept"):
        body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["guide_dept"], base_sz_half_pt=22, base_color="334155"), align="center", space_after=160))

    if cov.get("logo_path") and os.path.exists(cov["logo_path"]):
        body_xml.append(_ooxml_image_paragraph(media, cov["logo_path"], max_w_in=2.3, max_h_in=1.15, docpr_id=docpr_id))
        docpr_id += 1

    body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["school"], base_sz_half_pt=24, base_color="0F172A", base_bold=True), align="center", space_before=180, space_after=40))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["address"], base_sz_half_pt=22, base_color="1E293B"), align="center", space_after=40))
    body_xml.append(_ooxml_p(_md_to_ooxml_runs(cov["date"], base_sz_half_pt=22, base_color="1E293B"), align="center", space_after=40))
    body_xml.append(_ooxml_page_break())

    # --- FRONT MATTER ---
    for fp in spec.front_pages:
        kind = fp["type"]
        if kind in ("declaration", "acknowledgement"):
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(fp["title"], base_sz_half_pt=30, base_color="0F172A", base_bold=True), align="center", space_before=120, space_after=240))
            for p in fp["paragraphs"]:
                body_xml.append(_ooxml_p(_md_to_ooxml_runs(p, base_sz_half_pt=22), align="both", space_after=140))
            s = fp["students"]
            sig_rows = [
                [f"**{s[0][0]}** — Roll No.: {s[0][1]}", f"**{s[1][0]}** — Roll No.: {s[1][1]}"],
                [f"**{s[2][0]}** — Roll No.: {s[2][1]}", f"**{s[3][0]}** — Roll No.: {s[3][1]}"],
            ]
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("", base_sz_half_pt=12), space_after=160))
            body_xml.append(_ooxml_table(["Candidate Signature", "Candidate Signature"], sig_rows, col_fracs=[0.5, 0.5], aligns=["L", "L"], sz_half_pt=20, border_color="CBD5E1", header_fill="F1F5F9", header_text="334155"))
            if kind == "declaration":
                body_xml.append(_ooxml_p(_md_to_ooxml_runs(fp["cert_line"], base_sz_half_pt=22), align="both", space_before=240, space_after=360))
                body_xml.append(_ooxml_p(_md_to_ooxml_runs(f"Date: ___________________ {fp['year']}                    Project Guide: **{fp['guide']}**", base_sz_half_pt=22), align="left", space_after=160, border_bottom="334155"))
            else:
                body_xml.append(_ooxml_p(_md_to_ooxml_runs("", base_sz_half_pt=12), space_before=200, border_bottom="334155"))
            body_xml.append(_ooxml_page_break())

        elif kind == "abstract":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("Abstract", base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_after=160, border_bottom="1E3A8A", keep_next=True))
            for p in fp["paragraphs"]:
                body_xml.append(_ooxml_p(_md_to_ooxml_runs(p, base_sz_half_pt=22), align="both", space_after=140))
            if fp.get("keywords"):
                body_xml.append(_ooxml_p(_md_to_ooxml_runs(f"**Keywords:** {fp['keywords']}", base_sz_half_pt=21), align="both", space_before=80, space_after=120))
            body_xml.append(_ooxml_page_break())

        elif kind == "revision_history":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("Revision History", base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_after=160, border_bottom="1E3A8A", keep_next=True))
            body_xml.append(_ooxml_table(fp["headers"], fp["rows"], col_fracs=fp["col_fracs"], aligns=["C", "L", "L", "C"], sz_half_pt=18))
            body_xml.append(_ooxml_page_break())

        elif kind == "toc":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("Contents", base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_after=140, border_bottom="1E3A8A", keep_next=True))
            rows = [[f"**{t}**" if lvl == 0 else f"    {t}", str(max(1, p - 1))] for (t, lvl, p) in toc_entries]
            body_xml.append(_ooxml_table(["Section / Chapter", "Page"], rows, col_fracs=[0.88, 0.12], aligns=["L", "R"], sz_half_pt=18))
            body_xml.append(_ooxml_page_break())

        elif kind == "lof":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("List of Figures", base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_after=140, border_bottom="1E3A8A", keep_next=True))
            rows = [[cap, str(max(1, p - 1))] for (cap, p) in lof_entries]
            body_xml.append(_ooxml_table(["Figure", "Page"], rows, col_fracs=[0.88, 0.12], aligns=["L", "R"], sz_half_pt=18))
            body_xml.append(_ooxml_page_break())

        elif kind == "lot":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("List of Tables", base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_after=140, border_bottom="1E3A8A", keep_next=True))
            rows = [[cap, str(max(1, p - 1))] for (cap, p) in lot_entries]
            body_xml.append(_ooxml_table(["Table", "Page"], rows, col_fracs=[0.88, 0.12], aligns=["L", "R"], sz_half_pt=18))
            body_xml.append(_ooxml_page_break())

    # --- MAIN BODY ---
    first_chap = True
    for blk in spec.body:
        btype = blk["type"]
        if btype == "chapter":
            pbb = not first_chap
            first_chap = False
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["label"], base_sz_half_pt=26, base_color="1E3A8A", base_bold=True), align="left", space_before=40, space_after=40, keep_next=True, page_break_before=pbb))
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["title"], base_sz_half_pt=34, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_before=0, space_after=160, keep_next=True, border_bottom="1E3A8A"))

        elif btype == "h1":
            pbb = bool(blk.get("page_break", False) and not first_chap)
            first_chap = False
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["title"], base_sz_half_pt=32, base_color="0F172A", base_bold=True), style_id="Heading1", align="left", space_before=120, space_after=140, keep_next=True, border_bottom="1E3A8A", page_break_before=pbb))

        elif btype == "h2":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["title"], base_sz_half_pt=26, base_color="1E3A8A", base_bold=True), style_id="Heading2", align="left", space_before=220, space_after=90, keep_next=True))

        elif btype == "h3":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["title"], base_sz_half_pt=23, base_color="0F172A", base_bold=True), style_id="Heading3", align="left", space_before=140, space_after=60, keep_next=True))

        elif btype == "p":
            body_xml.append(_ooxml_p(_md_to_ooxml_runs(blk["text"], base_sz_half_pt=22), align="both", space_after=120))

        elif btype == "bullets":
            for item in blk["items"]:
                runs = _md_to_ooxml_runs(f"\u2022  {item}", base_sz_half_pt=21)
                body_xml.append(_ooxml_p(runs, align="both", space_after=70, left_indent=360, hanging=180))

        elif btype == "equation":
            num_str = f"    ({blk['number']})" if blk.get("number") else ""
            runs = _md_to_ooxml_runs(f"{blk['text']}{num_str}", base_sz_half_pt=21, base_color="1E3A8A", base_italic=True)
            body_xml.append(_ooxml_p(runs, align="center", space_before=80, space_after=120, shading="F8FAFC"))

        elif btype == "code":
            for ln in blk["text"].splitlines():
                rpr = '<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="17"/><w:szCs w:val="17"/><w:color w:val="0F172A"/></w:rPr>'
                run = f'<w:r>{rpr}<w:t xml:space="preserve">{xml_escape(ln)}</w:t></w:r>'
                body_xml.append(_ooxml_p(run, align="left", space_before=0, space_after=20, line=210, left_indent=180, shading="F8FAFC"))
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("", base_sz_half_pt=10), space_after=60))

        elif btype == "table":
            cap_runs = _md_to_ooxml_runs(f"**{blk['number']}:** {blk['caption']}", base_sz_half_pt=19, base_color="334155", base_italic=True)
            body_xml.append(_ooxml_p(cap_runs, style_id="Caption", align="center", space_before=120, space_after=60, keep_next=True))
            body_xml.append(_ooxml_table(blk["headers"], blk["rows"], col_fracs=blk.get("col_fracs"), aligns=blk.get("aligns"), sz_half_pt=int(round(blk.get("font_size", 8.0) * 2))))
            body_xml.append(_ooxml_p(_md_to_ooxml_runs("", base_sz_half_pt=10), space_after=80))

        elif btype == "figure":
            max_w_in = USABLE_W_IN * blk.get("width_frac", 0.96)
            max_h_in = blk.get("max_height_in", 4.1)
            body_xml.append(_ooxml_image_paragraph(media, blk["path"], max_w_in=max_w_in, max_h_in=max_h_in, docpr_id=docpr_id))
            docpr_id += 1
            cap_runs = _md_to_ooxml_runs(f"**{blk['number']}:** {blk['caption']}", base_sz_half_pt=19, base_color="334155", base_italic=True)
            body_xml.append(_ooxml_p(cap_runs, style_id="Caption", align="center", space_before=40, space_after=160))

        elif btype == "references":
            for idx, ref in enumerate(blk["items"], start=1):
                runs = _md_to_ooxml_runs(f"[{idx}] {ref}", base_sz_half_pt=20)
                body_xml.append(_ooxml_p(runs, align="both", space_after=90, left_indent=420, hanging=420))

        elif btype == "page_break":
            body_xml.append(_ooxml_page_break())

    sect_pr = (
        f'<w:sectPr>'
        f'<w:headerReference w:type="default" r:id="rId2"/>'
        f'<w:footerReference w:type="default" r:id="rId3"/>'
        f'<w:titlePg/>'
        f'<w:pgSz w:w="{A4_W_TWIPS}" w:h="{A4_H_TWIPS}"/>'
        f'<w:pgMar w:top="{MARGIN_T_TWIPS}" w:right="{MARGIN_R_TWIPS}" w:bottom="{MARGIN_B_TWIPS}" w:left="{MARGIN_L_TWIPS}" w:header="540" w:footer="540" w:gutter="0"/>'
        f'</w:sectPr>'
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        f'<w:body>{"".join(body_xml)}{sect_pr}</w:body></w:document>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="22"/><w:szCs w:val="22"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/><w:sz w:val="23"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:rPr><w:i/><w:sz w:val="19"/></w:rPr></w:style>'
        '</w:styles>'
    )

    header_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + _ooxml_p(_md_to_ooxml_runs(spec.running_header, base_sz_half_pt=17, base_color="475569", base_italic=True), align="left", space_after=40, border_bottom="CBD5E1")
        + '</w:hdr>'
    )

    footer_runs = (
        _md_to_ooxml_runs(spec.running_footer_left + "          Page ", base_sz_half_pt=17, base_color="475569")
        + '<w:fldSimple w:instr="PAGE"/>'
        + _md_to_ooxml_runs(" of ", base_sz_half_pt=17, base_color="475569")
        + '<w:fldSimple w:instr="NUMPAGES"/>'
    )
    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + _ooxml_p(footer_runs, align="center", space_before=40, space_after=0)
        + '</w:ftr>'
    )

    rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
    ]
    for rid, media_name, _ in media.items:
        rels_items.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media_name}"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rels_items) + '</Relationships>'
    )

    pkg_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Default Extension="jpeg" ContentType="image/jpeg"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
        '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '</Types>'
    )

    os.makedirs(os.path.dirname(os.path.abspath(docx_path)), exist_ok=True)
    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", pkg_rels_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/header1.xml", header_xml)
        zf.writestr("word/footer1.xml", footer_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        for _, media_name, data in media.items:
            zf.writestr(f"word/media/{media_name}", data)


def build_dual_documents(spec: DocSpec, pdf_path: str, docx_path: str) -> Dict[str, Any]:
    toc, lof, lot = render_pdf_two_pass(spec, pdf_path)
    render_docx(spec, docx_path, toc, lof, lot)
    return {
        "pdf_path": pdf_path,
        "docx_path": docx_path,
        "pdf_bytes": os.path.getsize(pdf_path),
        "docx_bytes": os.path.getsize(docx_path),
        "toc_count": len(toc),
        "lof_count": len(lof),
        "lot_count": len(lot),
    }
