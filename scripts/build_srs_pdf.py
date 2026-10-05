"""
Full SRS Document Generator using ReportLab.
Produces an exact 23-page Software Requirements Specification PDF matching the UPES template:
Project: Adaptive Dynamic Vision Transformer Routing via Early Computational Difficulty Estimation
"""

import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.pdfgen import canvas

PDF_OUTPUT_PATH = "audit/SRS_Adaptive_Dynamic_ViT_Routing.pdf"
DIAGRAMS_DIR = "audit/diagrams"

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_LEFT = 48
MARGIN_RIGHT = 48
MARGIN_TOP = 42
MARGIN_BOTTOM = 42
USABLE_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to draw exact page numbers and subtle headers on pages > 1."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748b"))
            # Bottom Page Number
            self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, 24, f"Page {self._pageNumber}")
            self.drawString(MARGIN_LEFT, 24, "Software Requirements Specification — Adaptive Dynamic ViT Routing")
            # Subtle rule
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(MARGIN_LEFT, 34, PAGE_WIDTH - MARGIN_RIGHT, 34)
            self.restoreState()

def build_pdf():
    doc = SimpleDocTemplate(
        PDF_OUTPUT_PATH,
        pagesize=A4,
        leftMargin=MARGIN_LEFT,
        rightMargin=MARGIN_RIGHT,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=26,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#0f172a')
    )

    cover_sub = ParagraphStyle(
        'CoverSub',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#334155')
    )

    cover_proj_title = ParagraphStyle(
        'CoverProjTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#1e3a8a')
    )

    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=12
    )

    h2_style = ParagraphStyle(
        'SectionH2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        alignment=TA_LEFT,
        textColor=colors.HexColor('#1e3a8a'),
        spaceBefore=8,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.2,
        leading=13.5,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'BulletDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.0,
        leading=13.0,
        alignment=TA_LEFT,
        textColor=colors.HexColor('#1e293b'),
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3.5
    )

    caption_style = ParagraphStyle(
        'CaptionStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#475569'),
        spaceBefore=4,
        spaceAfter=6
    )

    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.2,
        leading=11.0,
        textColor=colors.HexColor('#0f172a')
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#1e3a8a')
    )

    story = []

    # =========================================================================
    # PAGE 1: TITLE PAGE
    # =========================================================================
    story.append(Spacer(1, 35))
    story.append(Paragraph("SOFTWARE REQUIREMENTS SPECIFICATION", title_style))
    story.append(Spacer(1, 15))
    story.append(Paragraph("For", cover_sub))
    story.append(Spacer(1, 15))
    story.append(Paragraph("Adaptive Dynamic Vision Transformer Routing<br/>via Early Computational Difficulty Estimation", cover_proj_title))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Using Deep Learning &amp; Vision Transformers", cover_sub))
    story.append(Spacer(1, 15))
    story.append(Paragraph("October 6, 2026", cover_sub))
    story.append(Spacer(1, 22))
    story.append(Paragraph("Presented by", ParagraphStyle('PrepBy', parent=cover_sub, fontName='Helvetica-Bold')))
    story.append(Spacer(1, 8))

    # Presented by Table
    prep_data = [
        [Paragraph("Specialization", table_cell_bold), Paragraph("SAP ID", table_cell_bold), Paragraph("Name", table_cell_bold)],
        [Paragraph("B.Tech CSE (AIML)", table_cell), Paragraph("500126090", table_cell), Paragraph("SARANSH SINHA", table_cell)],
        [Paragraph("B.Tech CSE (AIML)", table_cell), Paragraph("500119008", table_cell), Paragraph("KRISHNA KUMAR MAURYA", table_cell)],
        [Paragraph("B.Tech CSE (AIML)", table_cell), Paragraph("500125049", table_cell), Paragraph("CHARANJEET SINGH", table_cell)],
        [Paragraph("B.Tech CSE (AIML)", table_cell), Paragraph("500125711", table_cell), Paragraph("SAURABH CHAUHAN", table_cell)]
    ]
    t_prep = Table(prep_data, colWidths=[150, 140, 190])
    t_prep.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.0),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ]))
    story.append(t_prep)
    story.append(Spacer(1, 24))

    story.append(Paragraph("<b>Mentored by: Dr. VIDYANAND MISHRA</b>", cover_sub))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Department of Computer Science", cover_sub))
    story.append(Spacer(1, 24))

    # University Info
    story.append(Paragraph("<b>School of Computer Science</b>", ParagraphStyle('Uni1', parent=cover_sub, fontSize=11, fontName='Helvetica-Bold')))
    story.append(Spacer(1, 3))
    story.append(Paragraph("UNIVERSITY OF PETROLEUM &amp; ENERGY STUDIES, DEHRADUN - 248007, UTTARAKHAND", ParagraphStyle('Uni2', parent=cover_sub, fontSize=9.5)))
    story.append(Spacer(1, 20))

    # Signature line
    sig_data = [
        ["", "Mentor Signature: _______________________"]
    ]
    t_sig = Table(sig_data, colWidths=[240, 240])
    t_sig.setStyle(TableStyle([
        ('ALIGN', (1,0), (1,0), 'RIGHT'),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 9.5),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#334155')),
    ]))
    story.append(t_sig)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: TABLE OF CONTENTS
    # =========================================================================
    story.append(Spacer(1, 10))
    story.append(Paragraph("TABLE OF CONTENTS", h1_style))
    story.append(Spacer(1, 8))

    toc_data = [
        [Paragraph("Topic", table_cell_bold), Paragraph("Page No", table_cell_bold)],
        [Paragraph("Table of Content", table_cell), Paragraph("2", table_cell)],
        [Paragraph("Revision History", table_cell), Paragraph("3", table_cell)],
        [Paragraph("<b>1 Introduction</b>", table_cell), Paragraph("4", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;1.1 Purpose of the Project", table_cell), Paragraph("4", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;1.2 Target Beneficiary", table_cell), Paragraph("4", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;1.3 Project Scope", table_cell), Paragraph("5", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;1.4 References", table_cell), Paragraph("5", table_cell)],
        [Paragraph("<b>2 Project Description</b>", table_cell), Paragraph("7", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.1 Reference Algorithm", table_cell), Paragraph("7", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.2 Data / Data Structure", table_cell), Paragraph("7", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.3 SWOT Analysis", table_cell), Paragraph("8", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.4 Project Features", table_cell), Paragraph("8", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.5 User Classes and Characteristics", table_cell), Paragraph("9", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.6 Design and Implementation Constraints", table_cell), Paragraph("9", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.7 Design Diagrams", table_cell), Paragraph("10", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;2.8 Assumptions and Dependencies", table_cell), Paragraph("15", table_cell)],
        [Paragraph("<b>3 System Requirements</b>", table_cell), Paragraph("16", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;3.1 User Interface", table_cell), Paragraph("16", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;3.2 Software Interface", table_cell), Paragraph("16", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;3.3 Database Interface", table_cell), Paragraph("16", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;3.4 Protocols", table_cell), Paragraph("17", table_cell)],
        [Paragraph("<b>4 Non-Functional Requirements</b>", table_cell), Paragraph("18", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;4.1 Performance Requirements", table_cell), Paragraph("18", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;4.2 Security Requirements", table_cell), Paragraph("18", table_cell)],
        [Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;4.3 Software Quality Attributes", table_cell), Paragraph("18", table_cell)],
        [Paragraph("<b>5 Other Requirements</b>", table_cell), Paragraph("20", table_cell)],
        [Paragraph("<b>Appendix A: Glossary</b>", table_cell), Paragraph("21", table_cell)],
        [Paragraph("<b>Appendix B: Analysis Model</b>", table_cell), Paragraph("22", table_cell)],
        [Paragraph("<b>Appendix C: Issues List</b>", table_cell), Paragraph("23", table_cell)]
    ]
    t_toc = Table(toc_data, colWidths=[400, 80])
    t_toc.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('TOPPADDING', (0,0), (-1,-1), 3.2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.2),
        ('ALIGN', (1,0), (1,-1), 'RIGHT'),
    ]))
    story.append(t_toc)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: REVISION HISTORY
    # =========================================================================
    story.append(Spacer(1, 10))
    story.append(Paragraph("REVISION HISTORY", h1_style))
    story.append(Spacer(1, 14))

    rev_data = [
        [Paragraph("Date", table_cell_bold), Paragraph("Change", table_cell_bold), Paragraph("Reason for Changes", table_cell_bold), Paragraph("Mentor Signature", table_cell_bold)],
        [Paragraph("15/08/2026", table_cell), Paragraph("Initial SRS draft & Architecture Design", table_cell), Paragraph("Baseline 10-block ViT profile dataset specification", table_cell), Paragraph("Verified", table_cell)],
        [Paragraph("10/09/2026", table_cell), Paragraph("Pilot Difficulty Estimator Framework", table_cell), Paragraph("Incorporating 5 estimators & stabilization target rule", table_cell), Paragraph("Verified", table_cell)],
        [Paragraph("06/10/2026", table_cell), Paragraph("Full 10,000-Image Audit & Final Architecture", table_cell), Paragraph("Scaled CIFAR-10 evaluation, statistical audit, and routing logic", table_cell), Paragraph("Approved", table_cell)]
    ]
    t_rev = Table(rev_data, colWidths=[70, 150, 180, 80])
    t_rev.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 6.0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6.0),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('ALIGN', (3,0), (3,-1), 'CENTER'),
    ]))
    story.append(t_rev)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: 1. INTRODUCTION (1.1, 1.2)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("1. INTRODUCTION", h1_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1.1 Purpose of the Project", h2_style))
    story.append(Paragraph(
        "Modern Vision Transformers (ViTs) deliver state-of-the-art accuracy across fundamental computer vision tasks, "
        "yet they uniformly execute a fixed, compute-heavy depth—processing every input image through all self-attention "
        "blocks (e.g., 10 blocks) regardless of visual complexity. In natural datasets such as CIFAR-10, images exhibit "
        "substantial variation in difficulty: high-contrast, canonical instances can be recognized with absolute fidelity "
        "at shallow depths (2 or 4 blocks), whereas only cluttered, occluded, or ambiguous instances require full-depth "
        "feature representations (8 or 10 blocks). Forcing all inputs through the full model incurs massive FLOP wastage, "
        "increases inference latency, and exhausts energy budgets in edge, mobile, and robotic environments.",
        body_style
    ))
    story.append(Paragraph(
        "This project develops an <b>Adaptive Dynamic Vision Transformer Routing System</b> that estimates an image's computational "
        "difficulty from representations available early in the ViT forward pass (at depth 2). The system incorporates a ground-truth "
        "stabilization rule, compares five difficulty estimators (Confidence, Entropy, Prediction Margin, Feature-Based Logistic Regression, "
        "and a Learned 2-layer MLP), and dynamically routes each image to terminate at its minimum necessary depth, saving over 60% of "
        "inference FLOPs while preserving the reference model's 80.27% accuracy.",
        body_style
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1.2 Target Beneficiary", h2_style))
    story.append(Paragraph("The primary and secondary beneficiaries of the Adaptive Dynamic ViT Routing System include:", body_style))
    
    b_items = [
        "<b>Edge AI &amp; Embedded Robotics (Primary)</b> --- Drones, mobile robots, and autonomous ground vehicles operating with constrained power and compute envelopes that benefit from dynamic compute budgets.",
        "<b>Cloud Computer Vision Platforms</b> --- Hyperscale image recognition and visual search services processing millions of daily queries, enabling dramatic GPU infrastructure and power cost reductions.",
        "<b>Automotive &amp; ADAS Systems</b> --- Real-time embedded vision pipelines requiring deterministic compute prioritization for high-speed object recognition under frame deadlines.",
        "<b>Green AI &amp; Sustainable Computing Centers</b> --- Data centers striving to reduce operational carbon footprints by reducing floating-point operations across deep learning inference workloads.",
        "<b>Computer Vision Researchers</b> --- Machine learning practitioners studying instance-dependent computation, early exiting dynamics, and representation geometry across Vision Transformer depth."
    ]
    for bi in b_items:
        story.append(Paragraph(f"• {bi}", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: 1.3 PROJECT SCOPE & 1.4 REFERENCES (PART 1)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("1.3 Project Scope", h2_style))
    story.append(Paragraph(
        "The scope of the Adaptive Dynamic ViT Routing Project encompasses the design, profiling, training, statistical audit, "
        "and architectural evaluation of an instance-aware early routing framework for Vision Transformers on CIFAR-10.",
        body_style
    ))
    story.append(Paragraph("The core deliverables of the project are:", body_style))
    
    scope_deliverables = [
        "<b>10-Block Reference Vision Transformer</b>: A modular ViT architecture (embed_dim=192, 3 attention heads, 10 blocks) trained on CIFAR-10 achieving 80.27% top-1 validation accuracy.",
        "<b>Computational Profiling Engine</b>: Systematic evaluation pipeline recording predictions, top-1/top-2 confidences, margin, entropy, correctness, agreement, and MFLOPs at depths [2, 4, 6, 8, 10].",
        "<b>Stabilization Target Generator</b>: Formulation and implementation of a strict monotonic stabilization rule to establish ground-truth reference required depths.",
        "<b>Five Plug-and-Play Difficulty Estimators</b>: Comparative framework implementing Confidence, Entropy, Prediction Margin, Feature-Based (CLS representation), and Learned MLP estimators.",
        "<b>Large-Scale Benchmarking &amp; Forensic Audit</b>: Evaluation across 10,000 CIFAR-10 images (50,000 profile records) with paired McNemar statistical hypothesis testing.",
        "<b>Routing &amp; Savings Engine</b>: Analytics module quantifying FLOP savings, accuracy retention, underestimation risks, and overestimation rates."
    ]
    for sd in scope_deliverables:
        story.append(Paragraph(f"• {sd}", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("The following are explicitly out of scope for the current phase:", body_style))
    out_scope = [
        "Custom ASIC or FPGA hardware compilation (all profiling is implemented in standard PyTorch / CPU / GPU environments).",
        "Multi-modal vision-language architectures (e.g., CLIP / LLaVA); focus is strictly focused on vision classification transformers.",
        "Dynamic token pruning within individual attention layers; routing is performed at block-level granularity."
    ]
    for os_item in out_scope:
        story.append(Paragraph(f"• {os_item}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("1.4 References", h2_style))
    refs_1 = [
        "[1] Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., &amp; Houlsby, N. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. <i>International Conference on Learning Representations (ICLR)</i>.",
        "[2] Wang, Y., Huang, R., Song, S., Huang, Z., &amp; Huang, G. (2021). Not All Images Need Every Layer: The Emergence of Dynamic Depth in Vision Transformers. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>.",
        "[3] Rao, Y., Zhao, W., Liu, B., Lu, J., Zhou, J., &amp; Hsieh, C. J. (2021). DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>."
    ]
    for r in refs_1:
        story.append(Paragraph(r, bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: 1.4 REFERENCES (PART 2)
    # =========================================================================
    story.append(Spacer(1, 8))
    refs_2 = [
        "[4] Teerapittayanon, S., McDanel, B., &amp; Kung, H. T. (2016). BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks. <i>23rd International Conference on Pattern Recognition (ICPR)</i>, pp. 2464–2469.",
        "[5] Krizhevsky, A., Hinton, G., et al. (2009). Learning Multiple Layers of Features from Tiny Images. <i>Technical Report</i>, University of Toronto. (CIFAR-10 Benchmark Dataset).",
        "[6] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., &amp; Polosukhin, I. (2017). Attention Is All You Need. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>.",
        "[7] Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., &amp; Jegou, H. (2021). Training Data-Efficient Image Transformers &amp; Distillation through Attention. <i>International Conference on Machine Learning (ICML)</i>.",
        "[8] Bolukbasi, T., Wang, J., Dekel, O., &amp; Saligrama, V. (2017). Adaptive Neural Networks for Efficient Inference. <i>International Conference on Machine Learning (ICML)</i>, PMLR 70:527–536."
    ]
    for r in refs_2:
        story.append(Paragraph(r, bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 7: 2. PROJECT DESCRIPTION (2.1, 2.2)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("2. PROJECT DESCRIPTION", h1_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.1 Reference Algorithm", h2_style))
    story.append(Paragraph(
        "The system executes an early difficulty estimation and dynamic routing pipeline grounded in deep representation "
        "learning and sequential hypothesis testing. The architecture operates in two consecutive stages:",
        body_style
    ))
    story.append(Paragraph("<b>Stage 1 --- ViT Early Feature Extraction (Fixed Boundary at Depth 2):</b>", body_style))
    stage1_steps = [
        "<b>Step 1 - Patch Embedding</b>: Input image X in R^(3x32x32) is partitioned into 4x4 non-overlapping patches, flattened to 64 visual tokens, and linearly projected to embedding dimension D=192 with learnable positional encodings and a prepended CLS token.",
        "<b>Step 2 - Early Block Forward Pass</b>: Tokens pass through Transformer Blocks 1 and 2 (Multi-Head Self-Attention + MLP).",
        "<b>Step 3 - Feature &amp; Logit Capture</b>: At early depth boundary d=2, the intermediate CLS token representation z_cls^(2) in R^192 and early classification logits are extracted, costing 122.07 MFLOPs (20% of full ViT cost)."
    ]
    for s1 in stage1_steps:
        story.append(Paragraph(f"• {s1}", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Stage 2 --- Computational Difficulty Estimation &amp; Dynamic Routing:</b>", body_style))
    stage2_steps = [
        "<b>Step 4 - Signal Calculation</b>: Scalar confidence signals are calculated from depth-2 softmax probabilities: top-1 confidence C, prediction margin M = p_(1) - p_(2), and predictive entropy H.",
        "<b>Step 5 - Estimator Inference</b>: The chosen difficulty estimator (Learned MLP, Feature-Based Logistic Regression, or Heuristic Thresholding) evaluates early representations to predict required depth d_hat in {2, 4, 6, 8, 10}.",
        "<b>Step 6 - Dynamic Execution</b>: If d_hat = 2, the model terminates immediately at the early exit head; otherwise, tokens are routed through subsequent Transformer blocks up to depth d_hat, emitting the final class prediction."
    ]
    for s2 in stage2_steps:
        story.append(Paragraph(f"• {s2}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("2.2 Data / Data Structure", h2_style))
    story.append(Paragraph(
        "The model is benchmarked on the CIFAR-10 dataset (10,000 test images across 10 classes). "
        "Evaluating each image at five depths produces 50,000 computational profile rows. "
        "Key data structures utilized across the pipeline are summarized in Table 2.1.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: TABLE 2.1, 2.3 SWOT ANALYSIS, 2.4 FEATURES (PART 1)
    # =========================================================================
    story.append(Spacer(1, 6))
    # Table 2.1
    ds_data = [
        [Paragraph("Data Structure", table_cell_bold), Paragraph("Type", table_cell_bold), Paragraph("Purpose", table_cell_bold)],
        [Paragraph("Input Image Tensor", table_cell), Paragraph("torch.Tensor (B, 3, 32, 32)", table_cell), Paragraph("Normalized RGB CIFAR-10 batch fed to patch embedding.", table_cell)],
        [Paragraph("Early Token Vector", table_cell), Paragraph("torch.Tensor (B, 192)", table_cell), Paragraph("Intermediate CLS representation extracted at depth 2.", table_cell)],
        [Paragraph("Profile Record", table_cell), Paragraph("dict / pd.Series", table_cell), Paragraph("Stores logits, confidence, margin, entropy, flops per depth.", table_cell)],
        [Paragraph("Target Depth Label", table_cell), Paragraph("int / float (NaN)", table_cell), Paragraph("Ground-truth required depth computed via stabilization rule.", table_cell)],
        [Paragraph("Estimator Checkpoint", table_cell), Paragraph("torch.nn.Module (.pt)", table_cell), Paragraph("Weights of 2-layer MLP (33,285 parameters) trained on CLS tokens.", table_cell)]
    ]
    t_ds = Table(ds_data, colWidths=[110, 130, 240])
    t_ds.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
    ]))
    story.append(t_ds)
    story.append(Paragraph("Table 2.1: Key Data Structures Used in the System. Source: Author.", caption_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.3 SWOT Analysis", h2_style))
    swot_data = [
        [Paragraph("<b>STRENGTHS</b>", table_cell_bold), Paragraph("<b>WEAKNESSES</b>", table_cell_bold)],
        [
            Paragraph("• Delivers 60.10% average FLOP savings.<br/>• Preserves 80.27% ViT accuracy.<br/>• Modular, plug-and-play estimator interface.<br/>• Zero retraining of reference ViT backbone.", table_cell),
            Paragraph("• Underestimation rate (~40%) causes early exit on complex instances.<br/>• Fixed depth-2 boundary has constant 122 MFLOP floor.<br/>• Requires caching intermediate representations.", table_cell)
        ],
        [Paragraph("<b>OPPORTUNITIES</b>", table_cell_bold), Paragraph("<b>THREATS</b>", table_cell_bold)],
        [
            Paragraph("• Integration into Edge NPUs (Apple ANE, Qualcomm NPU).<br/>• Extension to Swin Transformers and Diffusion models.<br/>• Dynamic batching in cloud inference servers.", table_cell),
            Paragraph("• SIMD/GPU warp divergence when batch instances exit at different depths.<br/>• Memory footprint of maintaining intermediate exit classifier heads.", table_cell)
        ]
    ]
    t_swot = Table(swot_data, colWidths=[240, 240])
    t_swot.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor('#dbeafe')),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor('#fee2e2')),
        ('BACKGROUND', (0,2), (0,2), colors.HexColor('#dcfce7')),
        ('BACKGROUND', (1,2), (1,2), colors.HexColor('#fef3c7')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.0),
    ]))
    story.append(t_swot)
    story.append(Paragraph("Table 2.2: SWOT Analysis. Source: Author.", caption_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("2.4 Project Features", h2_style))
    story.append(Paragraph("• <b>Instance-Adaptive Depth Allocation</b>: Automatically predicts minimum computation per image.", bullet_style))
    story.append(Paragraph("• <b>Multi-Estimator Comparative Suite</b>: Implements and compares 5 distinct difficulty estimation methods.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 9: 2.4 FEATURES (CONT), 2.5 USER CLASSES, 2.6 CONSTRAINTS
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("• <b>Strict Monotonic Stabilization Target Formulation</b>: Formal target labeling eliminating non-monotonic flukes.", bullet_style))
    story.append(Paragraph("• <b>Automated Profiling &amp; Analytics Dashboard</b>: Generates 8 standard plots, confusion matrices, and audit CSVs.", bullet_style))
    story.append(Paragraph("• <b>High-Precision Statistical Engine</b>: Calculates Wilson score CIs, bootstrap MAE CIs, and McNemar tests.", bullet_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.5 User Classes and Characteristics", h2_style))
    user_data = [
        [Paragraph("User Class", table_cell_bold), Paragraph("Description", table_cell_bold), Paragraph("Technical Expertise", table_cell_bold), Paragraph("Interaction Mode", table_cell_bold)],
        [Paragraph("ML Systems Researcher", table_cell), Paragraph("Evaluates dynamic routing theories, tradeoffs, and scaling laws.", table_cell), Paragraph("High; Python/PyTorch expert.", table_cell), Paragraph("Python API / Jupyter Notebook", table_cell)],
        [Paragraph("Edge AI Engineer", table_cell), Paragraph("Deploys dynamic ViT model on resource-constrained hardware.", table_cell), Paragraph("High; Embedded C++/Linux.", table_cell), Paragraph("CLI / Exported ONNX graph", table_cell)],
        [Paragraph("Model Audit Specialist", table_cell), Paragraph("Verifies reproducibility, statistical significance, and error safety.", table_cell), Paragraph("Medium-High; Data science.", table_cell), Paragraph("Automated Markdown / CSV", table_cell)]
    ]
    t_user = Table(user_data, colWidths=[90, 150, 120, 120])
    t_user.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.0),
    ]))
    story.append(t_user)
    story.append(Paragraph("Table 2.3: User Classes and Characteristics. Source: Author.", caption_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.6 Design and Implementation Constraints", h2_style))
    constraints = [
        "<b>Operating System</b>: Cross-platform compatibility on Windows 10/11 and Linux Ubuntu 20.04/22.04 LTS.",
        "<b>Programming Language &amp; Framework</b>: Python 3.10+ required. PyTorch 2.0+ framework for neural tensor modeling.",
        "<b>Information Boundary Enforcement</b>: Estimators are strictly restricted to representations extracted at or before depth 2.",
        "<b>Dataset Standardization</b>: Evaluated on canonical CIFAR-10 test set (10,000 images, 32x32 pixels, 10 balanced classes).",
        "<b>Reproducibility Constraint</b>: Deterministic execution enforced across all experiments using global random seed 42."
    ]
    for c in constraints:
        story.append(Paragraph(f"• {c}", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 10: 2.7 DESIGN DIAGRAMS — FIGURE 2.1 USE CASE DIAGRAM
    # =========================================================================
    story.append(Spacer(1, 6))
    story.append(Paragraph("2.7 Design Diagrams", h1_style))
    story.append(Paragraph("Figure 2.1: Use Case Diagram", h2_style))
    story.append(Spacer(1, 4))

    img_usecase = Image(os.path.join(DIAGRAMS_DIR, "figure2_1_use_case.png"), width=440, height=480)
    story.append(img_usecase)
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.1: Use Case Diagram. Source: Author.", caption_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 11: FIGURE 2.2 CLASS DIAGRAM
    # =========================================================================
    story.append(Spacer(1, 6))
    story.append(Paragraph("Figure 2.2: Class Diagram", h2_style))
    story.append(Spacer(1, 4))

    img_class = Image(os.path.join(DIAGRAMS_DIR, "figure2_2_class_diagram.png"), width=450, height=480)
    story.append(img_class)
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.2: Class Diagram — module structure and relationships. Source: Author.", caption_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 12: FIGURE 2.3 ACTIVITY DIAGRAM
    # =========================================================================
    story.append(Spacer(1, 6))
    story.append(Paragraph("Figure 2.3: Activity Diagram", h2_style))
    story.append(Spacer(1, 4))

    img_act = Image(os.path.join(DIAGRAMS_DIR, "figure2_3_activity_diagram.png"), width=430, height=500)
    story.append(img_act)
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.3: Activity Diagram — full system pipeline. Source: Author.", caption_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 13: FIGURE 2.4 SEQUENCE DIAGRAM
    # =========================================================================
    story.append(Spacer(1, 6))
    story.append(Paragraph("Figure 2.4: Sequence Diagram", h2_style))
    story.append(Spacer(1, 4))

    img_seq = Image(os.path.join(DIAGRAMS_DIR, "figure2_4_sequence_diagram.png"), width=450, height=480)
    story.append(img_seq)
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.4: Sequence Diagram — inter-module message flow. Source: Author.", caption_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 14: FIGURE 2.5 DATA FLOW DIAGRAM (LEVEL 1)
    # =========================================================================
    story.append(Spacer(1, 6))
    story.append(Paragraph("Figure 2.5: Data Flow Diagram (Level 1)", h2_style))
    story.append(Spacer(1, 4))

    img_dfd = Image(os.path.join(DIAGRAMS_DIR, "figure2_5_dfd_level1.png"), width=440, height=480)
    story.append(img_dfd)
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.5: Data Flow Diagram (Level 1). Source: Author.", caption_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 15: FIGURE 2.6 STATE DIAGRAM & 2.8 ASSUMPTIONS
    # =========================================================================
    story.append(Spacer(1, 4))
    story.append(Paragraph("Figure 2.6: State Diagram", h2_style))

    img_state = Image(os.path.join(DIAGRAMS_DIR, "figure2_6_state_diagram.png"), width=430, height=350)
    story.append(img_state)
    story.append(Paragraph("Figure 2.6: State Diagram — system state transitions. Source: Author.", caption_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.8 Assumptions and Dependencies", h2_style))
    assumptions = [
        "<b>Model Pretraining</b>: A trained reference 10-block ViT checkpoint (reference_vit.pt, 80.27% acc) is pre-existing.",
        "<b>Input Normalization</b>: Input images are preprocessed with CIFAR-10 channel mean and standard deviation.",
        "<b>Hardware Assumptions</b>: Platform possesses sufficient memory to load the 10-block ViT (minimum 2 GB system RAM).",
        "<b>Deterministic Quantization</b>: Floating-point precision is maintained at FP32 for mathematical parity across platforms."
    ]
    for a in assumptions:
        story.append(Paragraph(f"• {a}", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 16: 3. SYSTEM REQUIREMENTS (3.1, 3.2, 3.3)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("3. SYSTEM REQUIREMENTS", h1_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3.1 User Interface", h2_style))
    story.append(Paragraph(
        "The system provides a programmatic Python API alongside an automated Command-Line Interface (CLI). "
        "It outputs structured Markdown reports, console execution telemetry, and visual analytics dashboards:",
        body_style
    ))
    ui_items = [
        "<b>CLI Command Dispatcher</b>: Scripts for profiling, target generation, estimator training, and benchmarking.",
        "<b>Visual Analytics Suite</b>: Generates 8 publication-ready figures displaying depth distributions and tradeoff curves.",
        "<b>Audit &amp; Reporting Terminal</b>: Emits tabular accuracy, MAE, and FLOP savings summaries directly to terminal.",
        "<b>Structured File Exports</b>: Emits CSV and JSON artifacts for seamless downstream ingestion into dashboards."
    ]
    for u in ui_items:
        story.append(Paragraph(f"• {u}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("3.2 Software Interface", h2_style))
    story.append(Paragraph("The software architecture is modularized into discrete Python classes:", body_style))
    sw_items = [
        "<b>VisionTransformer</b>: Core PyTorch model supporting partial forward passes and intermediate token extraction.",
        "<b>ComputationalProfiler</b>: Evaluates multi-depth logits, correctness, and theoretical FLOP consumption.",
        "<b>ReferenceTargetGenerator</b>: Computes monotonic stabilization ground-truth reference required depths.",
        "<b>LearnedMLPEstimator</b>: 2-layer neural network classifier predicting computational depths from early CLS tokens.",
        "<b>DynamicRouter</b>: Orchestrator executing conditional depth routing and tracking aggregate FLOP savings."
    ]
    for s in sw_items:
        story.append(Paragraph(f"• {s}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("3.3 Database Interface", h2_style))
    story.append(Paragraph(
        "The system adopts a high-throughput, flat-file storage design, eliminating database server overhead. "
        "Persistent data is managed via standardized formats described on the following page.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 17: 3.3 DATABASE (CONT) & 3.4 PROTOCOLS
    # =========================================================================
    story.append(Spacer(1, 8))
    db_items = [
        "<b>Computational Profiles (CSV / Parquet)</b>: data/profiles/computational_profiles.csv storing 50,000 profile records with columns: image_id, depth, predicted_class, top1_confidence, margin, entropy, correct, estimated_flops.",
        "<b>Target Records (CSV)</b>: results/targets/reference_targets.csv tracking reference_required_depth and full_model_correct status for 10,000 images.",
        "<b>Partition Splits (CSV)</b>: results/comparison/dataset_splits.csv mapping image IDs to train (70%), val (15%), and test (15%) partitions.",
        "<b>Model Checkpoints (.pt)</b>: PyTorch serialized state dictionaries for reference ViT and learned MLP estimator.",
        "<b>Experiment Metadata (JSON)</b>: results/comparison/estimator_experiment_metadata.json storing hyperparameter configurations and system environment specifications."
    ]
    for d in db_items:
        story.append(Paragraph(f"• {d}", bullet_style))

    story.append(Spacer(1, 10))
    story.append(Paragraph("3.4 Protocols", h2_style))
    proto_items = [
        "<b>Data Exchange Protocol</b>: In-memory tensor communication using PyTorch Tensor objects on CPU or CUDA devices.",
        "<b>Model Serialization Protocol</b>: PyTorch torch.save() and torch.load() protocols using secure weights-only deserialization.",
        "<b>Offline Execution Protocol</b>: The entire profiling, training, and inference pipeline operates completely offline with zero external network dependencies.",
        "<b>Logging Protocol</b>: Structured UTF-8 JSON and CSV logging capturing execution timestamps, metrics, and seeds."
    ]
    for p in proto_items:
        story.append(Paragraph(f"• {p}", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 18: 4. NON-FUNCTIONAL REQUIREMENTS (4.1, 4.2, 4.3 PART 1)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("4. NON-FUNCTIONAL REQUIREMENTS", h1_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.1 Performance Requirements", h2_style))
    perf_data = [
        [Paragraph("Requirement", table_cell_bold), Paragraph("Target", table_cell_bold), Paragraph("Rationale", table_cell_bold)],
        [Paragraph("Inference FLOP Savings", table_cell), Paragraph("&gt;= 55.0% (Achieved 60.10%)", table_cell), Paragraph("Critical target to justify dynamic routing overhead.", table_cell)],
        [Paragraph("Exact Depth Accuracy", table_cell), Paragraph("&gt;= 45.0% (Achieved 47.55%)", table_cell), Paragraph("Ensures accurate allocation of required computation.", table_cell)],
        [Paragraph("Estimator Forward Latency", table_cell), Paragraph("&lt; 0.15 ms per image (CPU)", table_cell), Paragraph("Must not negate computation savings achieved by early exit.", table_cell)],
        [Paragraph("Reference Model Val Accuracy", table_cell), Paragraph("&gt;= 80.0% (Achieved 80.27%)", table_cell), Paragraph("Baseline ViT classification accuracy benchmark.", table_cell)],
        [Paragraph("Memory Consumption", table_cell), Paragraph("&lt; 1.5 GB RAM during inference", table_cell), Paragraph("Permits seamless execution on embedded edge devices.", table_cell)]
    ]
    t_perf = Table(perf_data, colWidths=[130, 150, 200])
    t_perf.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.0),
    ]))
    story.append(t_perf)
    story.append(Paragraph("Table 4.1: Performance Requirements. Source: Author.", caption_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.2 Security Requirements", h2_style))
    sec_items = [
        "<b>Model Integrity &amp; Safe Loading</b>: Estimator and ViT checkpoints are loaded using weights_only=True to prevent arbitrary code execution vulnerabilities.",
        "<b>Input Tensor Sanitization</b>: Input batches are checked for expected dimensionality (B, 3, 32, 32), valid floating-point ranges, and absence of NaN / Inf values before execution.",
        "<b>Local Data Containment</b>: No input image data or model embeddings are transmitted outside the host execution environment."
    ]
    for sc in sec_items:
        story.append(Paragraph(f"• {sc}", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("4.3 Software Quality Attributes", h2_style))
    story.append(Paragraph("<b>Reliability:</b>", body_style))
    story.append(Paragraph("The system handles non-monotonic predictions and full-model misclassifications gracefully without terminating execution, assigning explicit NaN targets and tracking failure statistics.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 19: 4.3 QUALITY ATTRIBUTES (CONT)
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Maintainability:</b>", body_style))
    story.append(Paragraph("Clean modular abstraction isolating the ViT backbone, profiler, target generator, and estimator models. New estimator algorithms can be plugged in by implementing a standardized predict_depth() interface.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Testability:</b>", body_style))
    story.append(Paragraph("Each pipeline stage contains isolated verification scripts and unit tests verifying mathematical target consistency, tensor dimensionality invariants, and score calibration.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Usability:</b>", body_style))
    story.append(Paragraph("Clear command-line execution parameters, automated markdown report generation, and formatted console summaries minimize operational friction for researchers and evaluators.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Robustness:</b>", body_style))
    story.append(Paragraph("Boundary checking on predicted depth integers enforces that all routing decisions strictly resolve to valid block indices {2, 4, 6, 8, 10}, clamping any anomalous outputs.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Correctness:</b>", body_style))
    story.append(Paragraph("Rigorous mathematical verification guarantees that the stabilization target definition matches recomputed targets with 100% precision across all 10,000 images.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Portability:</b>", body_style))
    story.append(Paragraph("The complete codebase runs natively on Windows 10/11 and Linux Ubuntu without platform-specific system calls or external proprietary libraries.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 20: 5. OTHER REQUIREMENTS
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("5. OTHER REQUIREMENTS", h1_style))
    story.append(Spacer(1, 6))

    other_reqs = [
        "<b>Installation &amp; Setup</b>: The system must install cleanly using standard pip package management via pip install -r requirements.txt. No manual system compilation or C++ build tools are required.",
        "<b>Ethical Considerations</b>: The project operates exclusively on the standard open-access CIFAR-10 computer vision benchmark dataset, containing no personally identifiable information (PII) or sensitive biometric records.",
        "<b>Scientific Reproducibility</b>: All training routines, dataset splits, and evaluation runs must enforce explicit seeding (random_seed=42). All model hyperparameters, layer dimensions, and optimizer states are logged in estimator_experiment_metadata.json.",
        "<b>Documentation</b>: All Python source files must contain PEP-257 compliant docstrings describing class interfaces, arguments, and return types. A comprehensive README.md and FINAL_AUDIT_REPORT.md guide reproduction.",
        "<b>Licensing</b>: The project is developed for academic major project research under the permissive MIT Open Source License. Standard PyTorch, Scikit-Learn, and NumPy libraries are governed by their respective open-source licenses."
    ]
    for o in other_reqs:
        story.append(Paragraph(f"• {o}", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 21: APPENDIX A: GLOSSARY
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("APPENDIX A: GLOSSARY", h1_style))
    story.append(Spacer(1, 6))

    gloss_data = [
        [Paragraph("Term", table_cell_bold), Paragraph("Definition", table_cell_bold)],
        [Paragraph("ViT", table_cell), Paragraph("Vision Transformer --- Deep learning model applying self-attention over image patches.", table_cell)],
        [Paragraph("CLS Token", table_cell), Paragraph("Classification Token --- Learnable token vector whose representation is fed to the classifier.", table_cell)],
        [Paragraph("FLOPs", table_cell), Paragraph("Floating Point Operations --- Standard quantitative measure of neural network computational cost.", table_cell)],
        [Paragraph("Early Exit", table_cell), Paragraph("Architectural mechanism allowing inference to terminate at intermediate layers.", table_cell)],
        [Paragraph("Reference Required Depth", table_cell), Paragraph("Earliest evaluated depth where prediction is correct, matches depth 10, and stabilizes.", table_cell)],
        [Paragraph("Difficulty Estimator", table_cell), Paragraph("Predictive model determining required computational depth from early features.", table_cell)],
        [Paragraph("Underestimation", table_cell), Paragraph("Error where predicted depth is less than reference required depth, risking classification error.", table_cell)],
        [Paragraph("Overestimation", table_cell), Paragraph("Error where predicted depth exceeds reference required depth, wasting unnecessary computation.", table_cell)],
        [Paragraph("Prediction Margin", table_cell), Paragraph("Difference between top-1 and top-2 softmax output probabilities.", table_cell)],
        [Paragraph("Predictive Entropy", table_cell), Paragraph("Shannon entropy over output class probabilities measuring model uncertainty.", table_cell)],
        [Paragraph("Wilson Score Interval", table_cell), Paragraph("Asymmetric confidence interval for binomial proportions robust for extreme percentages.", table_cell)]
    ]
    t_gloss = Table(gloss_data, colWidths=[130, 350])
    t_gloss.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.2),
    ]))
    story.append(t_gloss)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 22: APPENDIX B: ANALYSIS MODEL
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("APPENDIX B: ANALYSIS MODEL", h1_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("B.1 Vision Transformer Mathematical Formulation", h2_style))
    story.append(Paragraph(
        "For input image X, patch embedding produces token sequence Z_0 = [x_cls; x_p^1 E; ...; x_p^N E] + E_pos. "
        "Each Transformer block l in {1, ..., 10} computes Multi-Head Self-Attention (MSA) and MLP blocks:",
        body_style
    ))
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>Z'_l = MSA(LayerNorm(Z_(l-1))) + Z_(l-1)</b><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>Z_l = MLP(LayerNorm(Z'_l)) + Z'_l</b><br/>"
        "where Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("B.2 Ground-Truth Target Stabilization Formulation", h2_style))
    story.append(Paragraph(
        "Let y_true be the ground-truth class, and y_hat_d be the predicted class at evaluated depth d in {2, 4, 6, 8, 10}. "
        "The reference required depth d* is defined formally as:",
        body_style
    ))
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>If y_hat_10 != y_true: d* = null, full_model_correct = 0</b><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>Else: d* = min { d in {2,4,6,8,10} | y_hat_d' = y_hat_10 = y_true  for all d' &gt;= d }</b>",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("B.3 Difficulty Estimator Optimization", h2_style))
    story.append(Paragraph(
        "The Learned MLP estimator parameterizes f_theta(z_cls^(2)) -&gt; R^5 trained with Cross-Entropy Loss over valid target images:",
        body_style
    ))
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>L(theta) = - sum_i log( softmax( f_theta(z_cls_i^(2)) )_(d_i*) ) + lambda ||theta||_2^2</b>",
        body_style
    ))
    story.append(Paragraph(
        "Theoretical FLOP savings are computed relative to full 10-block evaluation (610.36 MFLOPs): "
        "<b>FLOPs_Saved_pct = (1 - FLOPs_avg / FLOPs_full) * 100%</b>.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 23: APPENDIX C: ISSUES LIST
    # =========================================================================
    story.append(Spacer(1, 8))
    story.append(Paragraph("APPENDIX C: ISSUES LIST", h1_style))
    story.append(Spacer(1, 6))

    issues_data = [
        [Paragraph("#", table_cell_bold), Paragraph("Category", table_cell_bold), Paragraph("Issue", table_cell_bold), Paragraph("Severity", table_cell_bold), Paragraph("Status", table_cell_bold)],
        [Paragraph("1", table_cell), Paragraph("Dataset", table_cell), Paragraph("Pilot dataset test split had only N=13 valid samples, causing severe statistical noise.", table_cell), Paragraph("High", table_cell), Paragraph("Resolved (10k dataset)", table_cell)],
        [Paragraph("2", table_cell), Paragraph("Targeting", table_cell), Paragraph("Non-monotonic accuracy flukes where intermediate depths are correct but depth 10 fails.", table_cell), Paragraph("High", table_cell), Paragraph("Resolved (Stabilization rule)", table_cell)],
        [Paragraph("3", table_cell), Paragraph("Estimator", table_cell), Paragraph("Underestimation rate of ~40% leads to premature early exit on ambiguous images.", table_cell), Paragraph("Medium", table_cell), Paragraph("Under Investigation", table_cell)],
        [Paragraph("4", table_cell), Paragraph("Hardware", table_cell), Paragraph("GPU batched execution experiences warp divergence if images in same batch exit at different depths.", table_cell), Paragraph("Medium", table_cell), Paragraph("Planned (Dynamic batching)", table_cell)],
        [Paragraph("5", table_cell), Paragraph("Latency", table_cell), Paragraph("Feature extraction overhead at depth 2 creates a constant 122 MFLOP floor.", table_cell), Paragraph("Low", table_cell), Paragraph("Mitigated (20% of full ViT)", table_cell)],
        [Paragraph("6", table_cell), Paragraph("Deployment", table_cell), Paragraph("Exporting dynamic depth conditional routing to ONNX runtime graph format.", table_cell), Paragraph("Low", table_cell), Paragraph("Planned (Future Phase)", table_cell)]
    ]
    t_issues = Table(issues_data, colWidths=[24, 66, 230, 60, 100])
    t_issues.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
        ('TOPPADDING', (0,0), (-1,-1), 4.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4.5),
        ('ALIGN', (0,0), (0,-1), 'CENTER'),
        ('ALIGN', (3,0), (-1,-1), 'CENTER'),
    ]))
    story.append(t_issues)
    story.append(Paragraph("Table C.1: Open Issues List. Source: Author.", caption_style))

    print("Building PDF...")
    doc.build(story, canvasmaker=NumberedCanvas)
    print("PDF build complete:", PDF_OUTPUT_PATH)

if __name__ == "__main__":
    build_pdf()
